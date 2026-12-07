#pragma once

#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

// SSD streaming of MoE routed expert weights
//
// Streamed layers do not materialize their ffn_*_exps tensors; instead each weight gets a
// device-side cache tensor of n_slots expert slabs, filled on demand from the GGUF file by an
// id-remapping custom op that runs on the CPU right after the router top-k. The remap only
// changes which cache slot an expert id resolves to - it never changes which experts the router
// selected, so streaming affects latency, not outputs.
//
// The cache is partitioned: its low slots permanently hold the experts of the same ids and are
// never evicted, the remaining slots form the dynamic pool the wave planner and the remap draw
// from. A host mirror holds the experts the partition does not cover, so their misses cross PCIe
// instead of reading the model file, and no expert is stored twice.
//
// Missing experts are loaded by a pool of I/O threads while the remap op waits; eviction is by
// decaying route hotness with an LRU tiebreak. Reads are buffered by default, or O_DIRECT with
// LLAMA_MOE_STREAM_DIRECT=1 (bypasses the page cache; recommended when the model far exceeds RAM).
//
// note: multiple contexts decoding the same streamed model concurrently are not supported -
// one context can evict slots referenced by the other's in-flight graph.

struct llama_moe_stream;

enum llama_moe_stream_slot_state : uint8_t {
    LLAMA_MOE_STREAM_SLOT_EMPTY    = 0,
    LLAMA_MOE_STREAM_SLOT_LOADING  = 1, // reserved, load queued or in flight
    LLAMA_MOE_STREAM_SLOT_RESIDENT = 2,
};

// one streamed weight tensor (gate/up/down or fused gate_up) of one layer
struct llama_moe_stream_weight {
    ggml_tensor * cache = nullptr; // cache tensor {ne0, ne1, n_slots}

    uint16_t file_idx  = 0; // GGUF split file index
    size_t   offs      = 0; // file offset of the full exps tensor data
    size_t   nb_expert = 0; // bytes per expert slab

    const uint8_t * host       = nullptr; // pinned host mirror of the unpinned experts, null when unmirrored
    uint32_t        host_first = 0;       // first expert the mirror holds
};

struct llama_moe_stream_layer;

// userdata of one wave's custom ops (multi-pass prefill): identifies which pass this is
struct llama_moe_stream_wave {
    llama_moe_stream_layer * sl   = nullptr;
    int32_t                  wave = -1;
};

// per-layer streaming state - also the userdata of the id-remapping custom op
struct llama_moe_stream_layer {
    llama_moe_stream * mgr = nullptr;

    int32_t  il       = -1;
    uint32_t n_expert = 0;
    uint32_t n_slots  = 0;
    uint32_t n_pinned = 0; // slots 0..n_pinned-1 permanently hold experts 0..n_pinned-1

    std::vector<llama_moe_stream_weight> weights; // 2 (fused gate_up + down) or 3 entries

    // residency state, guarded by mgr->mtx
    std::vector<int32_t>                 slot_expert;   // [n_slots] expert id or -1
    std::vector<uint8_t>                 slot_state;    // [n_slots] llama_moe_stream_slot_state
    // One queue item per (slot, weight), so the gate, up and down slabs of an expert load on
    // three workers at once. Loading them one after another on a single worker tripled the time a
    // layer waits, and the remap waits for the slowest expert of the layer - so that serial chain
    // set the decode rate. Both are bitmasks over weight index.
    std::vector<uint32_t>                slot_claimed;  // [n_slots] weights a worker owns
    std::vector<uint32_t>                slot_done;     // [n_slots] weights already loaded
    std::vector<uint64_t>                slot_gen;      // [n_slots] reservation generation
    std::vector<int64_t>                 slot_last_use; // [n_slots] LRU stamps
    std::unordered_map<int32_t, int32_t> expert_slot;   // RESIDENT and LOADING entries

    std::vector<uint32_t> route_hotness; // [n_expert] decayed selection counts, for eviction
    // Undecayed selection counts. route_hotness is halved every 64 tokens so that eviction
    // tracks recency, which also means an expert used steadily but rarely decays to 0 and
    // disappears from the saved ranking - capping how deep a warm can go. The residency tier
    // wants the opposite: a complete frequency ranking of everything the model actually uses.
    std::vector<uint32_t> route_total;   // [n_expert]
    std::vector<uint8_t>  seen;          // [n_expert] for cold-miss attribution
    int64_t use_counter = 0;

    // scratch for the remap callback
    std::vector<int32_t> uniq;
    std::vector<uint8_t> touched;
    std::vector<uint8_t> keep;         // [n_slots] slots the current call must not evict
    std::vector<int32_t> demand_slots; // slots the current call waits on

    // wave plan for multi-pass prefill (guarded by mgr->mtx): the touched experts are split into
    // plan_n_waves passes of at most plan_capacity experts each, run one pass at a time
    uint32_t plan_capacity  = 0;  // experts per wave, set at graph build
    uint32_t plan_n_waves   = 0;  // waves of the current call
    int32_t  plan_next_wave = -1; // wave expected to run next (ordering guard)
    std::vector<uint8_t> expert_wave; // [n_expert] wave each touched expert belongs to, 0xff = untouched
    std::vector<int32_t> plan_pool;   // resident slots the masked-out pairs of this wave park on
    std::vector<int32_t> pool_used;   // scratch: pool slots already used in the current token row

    std::vector<std::unique_ptr<llama_moe_stream_wave>> wave_ud; // stable per-wave op userdata

    // stable userdata for wave w (grows lazily); called at graph build time only
    llama_moe_stream_wave * wave_userdata(int32_t wave, uint32_t capacity);

    uint32_t weights_mask() const { return (1u << weights.size()) - 1u; }

    // whether the exps tensors passed to build_moe_ffn are this layer's cache tensors
    // (e.g. grovemoe evaluates a second, unstreamed expert group on the same layer index)
    bool matches(const ggml_tensor * gate, const ggml_tensor * up,
                 const ggml_tensor * down, const ggml_tensor * gate_up) const;
};

// one queued expert load
struct llama_moe_stream_work {
    llama_moe_stream_layer * sl = nullptr;

    int32_t  expert = -1;
    int32_t  slot   = -1;
    int32_t  widx   = 0; // index into layer->weights
    uint64_t gen    = 0; // stale unless it matches slot_gen[slot]
    uint32_t heat   = 0; // snapshot of route_total[expert], for the page-cache admission band
};

// one slab that has been read into staging and is waiting to go over PCIe
struct llama_moe_stream_upload {
    llama_moe_stream_layer * sl = nullptr;
    int32_t  slot = -1;
    int32_t  widx = 0;
    uint64_t gen  = 0;
    int32_t  buf  = -1;        // staging pool index, or -1 when src is used
    const uint8_t * src = nullptr; // a page-locked hot-file slab: no staging needed
};

struct llama_moe_stream {
    uint32_t n_slots      = 0; // expert cache slots per streamed layer
    uint32_t n_pinned     = 0; // slots holding the resident expert partition, never evicted
    int32_t  n_io_threads = 0;

    std::vector<std::unique_ptr<llama_moe_stream_layer>> layers; // [n_layer], null = not streamed

    llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct, uint64_t ram_budget);
    ~llama_moe_stream();

    llama_moe_stream_layer * layer(int32_t il) const {
        return il >= 0 && (size_t) il < layers.size() ? layers[il].get() : nullptr;
    }

    // registers a streamed weight of layer il and returns its cache tensor
    ggml_tensor * create_cache_tensor(
            int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
            uint16_t file_idx, size_t offs);

    // allocate the cache tensor buffers (after all create_cache_tensor calls)
    void alloc_bufs(bool no_alloc);

    // reopen the GGUF files for streaming reads
    void open_files(const std::vector<std::string> & paths);

    // keep the loader's mappings so a slab can be uploaded straight from the mapped file instead
    // of being copied into staging by a read first; verifies one slab before it trusts them
    void set_mappings(const llama_mmaps & mappings);

    std::vector<const uint8_t *> map_addr; // per file, null when not mapped or not trusted
    std::vector<size_t>          map_size;

    // Off by default: uploading from the mapping removes the read, but then the page faults happen
    // inside the CUDA copy, one cluster at a time and serialized across workers. Measured 2x worse
    // than reading into staging. LLAMA_MOE_STREAM_MMAP_COPY=1 to try it anyway.
    bool use_mmap_copy = false;

    llama_memory_ranges pf_ranges; // scratch for the per-call batched prefetch, guarded by mtx

    // partition the experts: the low ids stay resident in the cache slots, the rest are mirrored
    // in pinned host memory and cross PCIe on demand, so no expert is stored twice
    void pin_partition(uint32_t n_expert_used);
    void fill_host_mirror();

    size_t size_bufs() const;

    void print_stats() const;

    // Persisted route hotness, so a restart does not have to rediscover the hot expert set.
    // Reaching steady state from empty takes 400-600 tokens here, most of it spent filling the
    // OS page cache by demand misses; replaying a saved ranking pulls that work forward.
    // LLAMA_MOE_STREAM_HEAT=<path> enables both halves. Steady-state speed is unchanged -
    // residency was measured not to set it - this only shortens the warm-up.
    void save_heat() const;
    void warm_from_heat();

    std::string heat_path;    // empty = disabled
    int64_t     heat_save_every = 0; // remap calls between saves (0 = only at shutdown)
    int64_t     heat_last_save  = 0;
    double      warm_extra_gb = 0.0; // LLAMA_MOE_STREAM_WARM_GB: also pull this much into the
                                     // page cache beyond what fits in the device cache
    void print_stats_delta(); // compact periodic line while LLAMA_MOE_STREAM_DEBUG is set

    // pinned host buffer type of the cache device, or null when the backend has none
    ggml_backend_buffer_type_t pinned_buft() const;

    // distinct bytes-per-expert of the streamed weights of one layer (gate, up, down)
    std::vector<size_t> slab_sizes() const;

    bool use_pinned_staging = true; // LLAMA_MOE_STREAM_PINNED=0 to force plain host memory

    int64_t dbg_every     = 0; // remap calls between periodic stat lines (0 = off)
    int64_t dbg_last_call = 0;
    struct { int64_t hit=0, miss=0, cold=0, stall=0, buf=0, nobuf=0, read=0, up=0,
                     fast=0, med=0, slow=0, remap=0; } dbg_prev;

    bool use_direct_io = false; // O_DIRECT streaming reads (LLAMA_MOE_STREAM_DIRECT), no page cache

    llama_files files; // privately reopened GGUF files, same indices as the loader's

    // OS-page-cache admission band (LLAMA_MOE_STREAM_ADMIT=lo:hi, over route_hotness).
    //
    // Every buffered read of an expert slab also installs it in the page cache, which is the L2
    // behind the VRAM cache. That is indiscriminate: a cold expert touched once evicts a warm one,
    // and an expert hot enough to hold an L1 slot forever is cached twice over - in VRAM and in
    // RAM - for no benefit. Slabs whose route hotness falls outside [lo, hi] are read with
    // FILE_FLAG_NO_BUFFERING instead, so they neither consult nor disturb the page cache.
    uint32_t admit_lo = 0;
    uint32_t admit_hi = UINT32_MAX;

    // One handle PER I/O WORKER per file, not one shared handle per file.
    //
    // A Windows file HANDLE opened without FILE_FLAG_OVERLAPPED is a *synchronous* file object:
    // the I/O manager holds its lock for the duration of every ReadFile, so concurrent positional
    // reads through one handle queue behind each other however many threads issue them. Measured
    // on this drive with 6 threads and 448 KiB reads (bench/qd.py):
    //      one shared handle    0.86 GB/s unbuffered / 1.81 GB/s buffered
    //      one handle each      2.21 GB/s unbuffered / 5.80 GB/s buffered
    // That single-handle serialization is why --moe-stream-io-threads, splitting an expert into
    // three parallel weight loads, and removing the old global io mutex all measured as no-ops:
    // the queue depth was pinned at 1 by the file object, not by the caller.
    std::vector<std::vector<void *>> h_nobuf; // [worker][file] FILE_FLAG_NO_BUFFERING, or empty

    // Expert slabs are read at random over a file far larger than RAM. fopen leaves the Windows
    // cache manager free to apply its sequential heuristics, which read ahead past each slab and
    // mark the pages for early trim - wasted bandwidth, and it evicts the slabs worth keeping.
    // FILE_FLAG_RANDOM_ACCESS turns both off while keeping the reads buffered.
    std::vector<std::vector<void *>> h_rand; // [worker][file]
    bool one_handle = false; // LLAMA_MOE_STREAM_ONE_HANDLE=1: route every worker through set 0
    bool use_random_access = true; // LLAMA_MOE_STREAM_RANDOM_ACCESS=0 to use the plain handles

    bool serial_io = false; // LLAMA_MOE_STREAM_SERIAL_IO=1 restores the old seek+read under a lock

    bool l2_direct = false; // LLAMA_MOE_STREAM_L2_DIRECT=1 uploads from the arena, no pinned staging

    // Writable host memory can be pinned here even though read-only mappings cannot
    // (cudaDevAttrHostRegisterSupported is 1, ReadOnlySupported is 0), so the L2 arena can be
    // pinned and uploaded from directly - which removes the arena->staging copy.
    // LLAMA_MOE_STREAM_L2_PIN=0 to keep it pageable.
    bool l2_pin = true;

    bool split_weights = true; // LLAMA_MOE_STREAM_SPLIT_WEIGHTS=0 loads an expert on one worker

    // LLAMA_MOE_STREAM_TRACE=<path> appends every decode routing decision as
    //   int32 layer, int32 n_ids, int32 ids[n_ids]
    // so cache policies can be scored offline against the same trace
    FILE * trace = nullptr;

    size_t ram_budget = 0; // pinned host mirror budget in bytes
    std::vector<ggml_backend_buffer_ptr> host_bufs;

    size_t  max_nb_expert      = 0;
    int64_t hot_decay_interval = 0; // remap calls between route-hotness halvings (0 = no decay)

    std::vector<std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctxs; // one per buft
    std::vector<ggml_backend_buffer_ptr> bufs;

    // load pool (queue and all layer residency state guarded by mtx)
    mutable std::mutex      mtx;
    std::condition_variable cv_work; // queued work or shutdown
    std::condition_variable cv_done; // a load committed or failed

    std::deque<llama_moe_stream_work> q_demand;

    std::vector<std::thread> workers;
    bool workers_started = false;
    bool shutting_down   = false;
    bool load_failed     = false;

    bool debug = false;

    struct {
        int64_t n_calls     = 0; // remap invocations
        int64_t n_hit       = 0; // touched experts already resident or loading
        int64_t n_miss      = 0; // demand loads issued
        int64_t n_miss_cold = 0; // first-ever touch of an expert
        int64_t t_stall_us  = 0; // wait time in miss handling
        int64_t t_remap_us  = 0; // whole remap callback, wait included - the serial MoE cost
        int64_t t_read_us   = 0; // summed over workers, so it can exceed wall time
        int64_t t_upload_us = 0; // host -> device copy of the slabs

        // slab reads bucketed by latency: a page-cache hit is a memcpy and lands far below the
        // time even one NVMe read takes, so the split says how much of the tail is really on disk
        int64_t n_fast = 0; // < 150 us
        int64_t n_med  = 0; // < 600 us
        int64_t n_slow = 0;

        int64_t n_buffered   = 0; // slab reads that went through the page cache (inside the band)
        int64_t n_unbuffered = 0; // slab reads that bypassed it (outside the band)

        int64_t n_wave_calls     = 0; // wave-ids invocations (>= n_calls under multi-pass prefill)
        int64_t n_waves_run      = 0; // non-empty waves
        int64_t n_preload_issued = 0; // next-wave loads started during a wave's compute
        int64_t n_preload_ready  = 0; // wave experts already resident from the previous preload
        int64_t t_stall_wave_us  = 0; // wait time in wave miss handling
    } stats;

    // Page-locked hot-expert file (LLAMA_MOE_STREAM_HOT=<path>, built by bench/mkhot.py).
    //
    // A page-cache hit is cheap in I/O terms and expensive in memory terms: ReadFile memcpies
    // the slab into pinned staging and the DMA then reads those bytes back, so delivering one
    // byte to VRAM costs three passes over DRAM. On DDR4-2400 that, not the SSD, is what the
    // stall is made of.
    //
    // ggml's own host registration asks for cudaHostRegisterReadOnly, which WDDM does not
    // support here, so a read-only GGUF mapping can never be locked. A mapping opened
    // READ-WRITE can be: measured 9.6-11.7 GB/s of DMA straight out of a registered 12 GiB
    // file mapping with no copy at all (scratchpad/pinmap.cu). So the hottest experts get
    // their own file, mapped read-write, locked once at startup, and uploaded in place -
    // one DRAM pass instead of three, and locked pages can never fall back to disk.
    std::string hot_path;              // empty = disabled
    void *      hot_base = nullptr;    // the mapped, locked region
    size_t      hot_size = 0;
    void *      hot_file = nullptr;    // Windows HANDLEs, kept so they can be closed
    void *      hot_map  = nullptr;
    bool        hot_locked = false;
    bool      (*host_lock)(void *, size_t) = nullptr;
    void      (*host_unlock)(void *)       = nullptr;
    // (split index << 48 | byte offset of the slab in that split) -> offset inside hot_base.
    // Keyed on where the slab lives in the GGUF, never on (layer, weight position): a layer's
    // weights are registered in model-builder order, and qwen4exp creates ffn_down_exps before
    // gate/up, so a positional key silently serves the wrong tensor - fast, and all "!!!!".
    std::unordered_map<uint64_t, size_t> hot_index;

    void open_hot_file();
    void close_hot_file();
    const uint8_t * hot_lookup(uint16_t file_idx, size_t src_offs, size_t nb) const;

    // Decoupled upload.
    //
    // With the read and the upload done back to back on the same worker, a layer costs
    // (slowest read) + (all of its uploads), because every item's read finishes at about the
    // same moment and the copies then queue on the one copy engine. Reads go through a staging
    // pool instead and one uploader thread drains it, so a slab crosses PCIe while the other
    // workers are still reading, and the uploader synchronizes once per drain rather than once
    // per slab - 10.3 -> 12.8 GB/s on this link (scratchpad/h2d.cu).
    //
    // MEASURED: this loses slightly (10.5-10.7 vs 10.9 tok/s), so it is OFF by default -
    // LLAMA_MOE_STREAM_ASYNC_UP=1 to enable. The reason it does not pay here is that a layer
    // only has ~8 slabs and they finish reading at very different times (page cache ~150 us,
    // disk ~800 us), so the uploader drains one or two at a time and never forms the batch
    // the one-sync-per-batch win needs, while the extra hand-off costs a thread wake per slab.
    void (*h2d_async)(ggml_tensor *, const void *, size_t, size_t) = nullptr;
    void (*h2d_sync)(void) = nullptr;
    bool async_upload = false;

    ggml_backend_buffer_t         staging_buf = nullptr; // one pinned allocation, n_staging slabs
    uint8_t *                     staging_base = nullptr;
    size_t                        staging_stride = 0;
    int32_t                       n_staging = 0;
    std::vector<int32_t>          staging_free;  // free list of slab indices
    std::deque<llama_moe_stream_upload> q_upload;
    std::condition_variable       cv_upload;     // work for the uploader, or a freed staging slab
    std::thread                   uploader;

    void uploader_loop();
    bool init_staging_pool();
    void free_staging_pool();

    // internals
    void start_workers_locked();
    void worker_loop(int32_t wid);
    int32_t pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const;
    void reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot);
    void enqueue_weights_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot);

    // multi-pass prefill helpers (called by llama_moe_stream_wave_ids, all under mtx)
    void plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n); // wave 0: build the plan
    void stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl, int32_t w, uint32_t n_ids); // make wave w resident + preload next
    void emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out, int32_t w, uint32_t n_ids, int64_t n_tok); // write the slot ids
};

// callback of the id-remapping custom op inserted by build_moe_ffn
void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata);

// callbacks of the multi-pass prefill custom ops inserted by build_moe_ffn when a ubatch touches
// more experts than the cache holds; each src[0] is the contiguous selected ids
//   wave_ids:  makes wave w's expert slice resident and emits slot ids (masked pairs park on a pool)
//   wave_mask: emits 1.0 for pairs belonging to wave w, 0.0 otherwise
void llama_moe_stream_wave_ids (ggml_tensor * dst, int ith, int nth, void * userdata);
void llama_moe_stream_wave_mask(ggml_tensor * dst, int ith, int nth, void * userdata);
