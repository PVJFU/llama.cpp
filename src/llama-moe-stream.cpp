#include "llama-moe-stream.h"

#include <atomic>
#include <chrono>
#include <functional>

#include "llama-impl.h"

#include "ggml-backend.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#ifdef _WIN32
#include <malloc.h>
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

static const uint32_t MOE_STREAM_IO_THREADS_DEFAULT = 9;
static const uint32_t MOE_STREAM_IO_THREADS_MAX     = 32;
static const int64_t  MOE_STREAM_HOT_DECAY_TOKENS   = 64;

// O_DIRECT alignment: 4096 is a multiple of any device logical block size (512/4096), so it is
// universally valid, and reading a few extra KB of head/tail padding per slab is negligible
static const size_t MOE_STREAM_DIRECT_ALIGN = 4096;

// demand loads a worker drains per pass; one stream sync amortizes over the whole batch
static const size_t MOE_STREAM_UPLOAD_BATCH = 16;
static const size_t MOE_STREAM_FILL_CHUNK   = 64ull*1024*1024; // bulk read size of the load-time fills

// saturating increment - route-hotness counters accumulate over a whole run and must not wrap
static uint32_t sat_inc(uint32_t & c) {
    if (c < UINT32_MAX - 1) {
        c++;
    }
    return c;
}

// page-aligned allocation, required both for O_DIRECT reads and for Metal private-buffer uploads
static void * moe_aligned_alloc(size_t n) {
#ifdef _WIN32
    return _aligned_malloc(n, MOE_STREAM_DIRECT_ALIGN);
#else
    void * p = nullptr;
    if (posix_memalign(&p, MOE_STREAM_DIRECT_ALIGN, n) != 0) {
        p = nullptr;
    }
    return p;
#endif
}

static void moe_aligned_free(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

#ifdef _WIN32
// positional read on a Windows HANDLE; see the note in llama_moe_stream_pread
static bool llama_moe_stream_win_pread(void * handle, void * dst, size_t len, uint64_t offs) {
    const HANDLE h = (HANDLE) handle;
    uint8_t *    p = (uint8_t *) dst;
    while (len > 0) {
        OVERLAPPED ov = {};
        ov.Offset     = (DWORD) (offs & 0xffffffffull);
        ov.OffsetHigh = (DWORD) (offs >> 32);

        DWORD       got  = 0;
        const DWORD want = (DWORD) std::min<size_t>(len, 32u*1024*1024);
        if (!ReadFile(h, p, want, &got, &ov) || got == 0) {
            return false;
        }
        p    += got;
        offs += got;
        len  -= got;
    }
    return true;
}

// FILE_FLAG_NO_BUFFERING read: the bytes land in staging without passing through the page cache,
// so this read neither hits nor fills the OS-page-cache L2. Offset, length and buffer must all be
// sector-aligned, hence the head/tail padding - the caller's staging has 2*ALIGN of slack for it.
static const uint8_t * llama_moe_stream_pread_nb(void * handle, uint8_t * staging, size_t len, size_t offs) {
    const size_t a     = MOE_STREAM_DIRECT_ALIGN;
    const size_t aoffs = offs & ~(a - 1);
    const size_t head  = offs - aoffs;
    const size_t total = ((head + len + a - 1)/a)*a;
    if (!llama_moe_stream_win_pread(handle, staging, total, aoffs)) {
        return nullptr;
    }
    return staging + head;
}
#endif

// read len bytes at file offset offs into staging (thread-safe positional read); staging must have
// room for len (+ 2*MOE_STREAM_DIRECT_ALIGN when direct). returns a pointer to the len bytes
// within staging, or nullptr on failure
static const uint8_t * llama_moe_stream_pread(llama_file & file, uint8_t * staging, size_t len, size_t offs, bool direct, bool serialize = false) {
#ifdef _WIN32
    GGML_UNUSED(direct);
    // ReadFile honours the offset in OVERLAPPED even on a synchronous handle, and leaves the
    // shared file pointer out of it, so this is a real positional read: no seek, no lock, and
    // n_io_threads loads actually run concurrently. The seek+read pair this replaces needed a
    // global mutex, which pinned every expert load to queue depth 1 - measured on this drive,
    // the 490 KiB/879 KiB expert slabs run at ~1.0 GB/s at depth 1 and ~2.8 GB/s at depth 4.
    if (serialize) {
        static std::mutex io_mtx;
        std::lock_guard<std::mutex> lock(io_mtx);
        try {
            file.seek(offs, SEEK_SET);
            file.read_raw(staging, len);
            return staging;
        } catch (...) {
            return nullptr;
        }
    }

    const HANDLE h = (HANDLE) _get_osfhandle(file.file_id());
    if (h == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    if (!llama_moe_stream_win_pread(h, staging, len, offs)) {
        return nullptr;
    }
    return staging;
#else
    const int fd = file.file_id();

    if (direct) {
        // O_DIRECT requires the offset, length, and buffer all block-aligned
        const size_t a     = MOE_STREAM_DIRECT_ALIGN;
        const size_t aoffs = offs & ~(a - 1);
        const size_t head  = offs - aoffs;
        const size_t total = ((head + len + a - 1)/a)*a;
        ssize_t r;
        do {
            r = pread(fd, staging, total, aoffs);
        } while (r < 0 && errno == EINTR);
        if (r < 0 || (size_t) r < head + len) {
            return nullptr;
        }
        return staging + head;
    }

    uint8_t * p    = staging;
    size_t    left = len;
    while (left > 0) {
        const ssize_t r = pread(fd, p, left, offs);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            return nullptr;
        }
        if (r == 0) {
            return nullptr; // unexpected EOF
        }
        p    += r;
        offs += (size_t) r;
        left -= (size_t) r;
    }
    return staging;
#endif
}

// true iff all of the given exps tensors are this layer's cache tensors - guards against a second,
// non-streamed expert group on the same layer index (e.g. grovemoe chexps)
bool llama_moe_stream_layer::matches(const ggml_tensor * gate, const ggml_tensor * up,
                                     const ggml_tensor * down, const ggml_tensor * gate_up) const {
    auto is_cache = [this](const ggml_tensor * t) {
        for (const auto & w : weights) {
            if (w.cache == t) {
                return true;
            }
        }
        return false;
    };

    size_t n = 0;
    for (const ggml_tensor * t : { gate, up, down, gate_up }) {
        if (t == nullptr) {
            continue;
        }
        if (!is_cache(t)) {
            return false;
        }
        n++;
    }

    return n > 0 && n == weights.size();
}

// sizes the per-layer table and clamps the I/O thread count; workers are spawned lazily on first use
llama_moe_stream::llama_moe_stream(uint32_t n_layer, uint32_t n_slots, int32_t n_io_threads, bool direct, uint64_t ram_budget)
        : n_slots(n_slots), ram_budget(ram_budget) {
    layers.resize(n_layer);

    this->n_io_threads = n_io_threads <= 0 ? MOE_STREAM_IO_THREADS_DEFAULT : n_io_threads;
    this->n_io_threads = std::min<int32_t>(this->n_io_threads, MOE_STREAM_IO_THREADS_MAX);

    debug         = std::getenv("LLAMA_MOE_STREAM_DEBUG") != nullptr;

    if (const char * e = std::getenv("LLAMA_MOE_STREAM_ADMIT")) {
        long long lo = 0, hi = -1;
        if (sscanf(e, "%lld:%lld", &lo, &hi) >= 1) {
            admit_lo = lo > 0 ? (uint32_t) lo : 0;
            admit_hi = hi > 0 ? (uint32_t) hi : UINT32_MAX;
        }
    }
    // Reproduces the pre-fix behaviour - every worker through handle set 0 - so the cost of
    // the shared synchronous file object can be A/B'd on one binary. See bench/qd.py.
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_ONE_HANDLE")) {
        one_handle = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_ASYNC_UP")) {
        async_upload = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_PINNED")) {
        use_pinned_staging = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_MMAP_COPY")) {
        use_mmap_copy = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_RANDOM_ACCESS")) {
        use_random_access = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_TRACE")) {
        trace = fopen(e, "wb");
        if (trace == nullptr) {
            LLAMA_LOG_WARN("%s: cannot open trace file %s\n", __func__, e);
        }
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_SPLIT_WEIGHTS")) {
        split_weights = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_L2_DIRECT")) {
        l2_direct = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_L2_PIN")) {
        l2_pin = atoi(e) != 0;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_SERIAL_IO")) {
        serial_io = atoi(e) != 0;
        if (serial_io) {
            use_mmap_copy     = false;
            use_random_access = false;
        }
    }
    if (debug) {
        dbg_every = 48*32;
    }
    use_direct_io = direct;
}

// stop and join the I/O workers before the cache buffers and files they use are destroyed
llama_moe_stream::~llama_moe_stream() {
    save_heat();

    {
        std::lock_guard<std::mutex> lock(mtx);
        shutting_down = true;
        q_demand.clear();
    }
    cv_work.notify_all();
    cv_upload.notify_all();
    for (auto & w : workers) {
        w.join();
    }
    if (uploader.joinable()) {
        uploader.join();
    }
    free_staging_pool();

#ifdef _WIN32
    for (const auto * v : { &h_nobuf, &h_rand }) {
        for (const auto & per_file : *v) {
            for (void * h : per_file) {
                if (h != nullptr) {
                    CloseHandle((HANDLE) h);
                }
            }
        }
    }
#endif
    h_nobuf.clear();
    h_rand.clear();
    close_hot_file();

    if (trace != nullptr) {
        fclose(trace);
        trace = nullptr;
    }
}

ggml_tensor * llama_moe_stream::create_cache_tensor(
        int32_t il, ggml_backend_buffer_type_t buft, const ggml_tensor * meta,
        uint16_t file_idx, size_t offs) {
    GGML_ASSERT(il >= 0 && (size_t) il < layers.size());
    GGML_ASSERT(ggml_is_contiguous(meta));
    GGML_ASSERT(meta->ne[2] > 0 && meta->ne[3] == 1);

    const uint32_t n_expert  = meta->ne[2];
    const size_t   nb_expert = ggml_nbytes(meta) / n_expert;
    GGML_ASSERT(nb_expert * n_expert == ggml_nbytes(meta));
    GGML_ASSERT(n_slots > 0 && n_slots < n_expert);

    ggml_context * ctx = nullptr;
    for (auto & [cur_buft, cur_ctx] : ctxs) {
        if (cur_buft == buft) {
            ctx = cur_ctx.get();
            break;
        }
    }
    if (ctx == nullptr) {
        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead()*(layers.size()*4 + 1),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ctx = ggml_init(params);
        if (ctx == nullptr) {
            throw std::runtime_error("failed to create ggml context for MoE expert streaming");
        }
        ctxs.emplace_back(buft, ctx);
    }

    ggml_tensor * cache = ggml_new_tensor_3d(ctx, meta->type, meta->ne[0], meta->ne[1], n_slots);
    ggml_format_name(cache, "%s.stream_cache", meta->name);
    GGML_ASSERT(ggml_nbytes(cache) == nb_expert * n_slots);

    auto & sl = layers[il];
    if (!sl) {
        sl = std::make_unique<llama_moe_stream_layer>();
        sl->mgr      = this;
        sl->il       = il;
        sl->n_expert = n_expert;
        sl->n_slots  = n_slots;
        sl->slot_expert  .resize(n_slots, -1);
        sl->slot_state   .resize(n_slots, LLAMA_MOE_STREAM_SLOT_EMPTY);
        sl->slot_claimed .resize(n_slots, 0);
        sl->slot_done    .resize(n_slots, 0);
        sl->slot_gen     .resize(n_slots, 0);
        sl->slot_last_use.resize(n_slots, 0);
        sl->route_hotness.resize(n_expert, 0);
        sl->route_total.resize(n_expert, 0);
        sl->seen         .resize(n_expert, 0);
        sl->keep         .resize(n_slots, 0);
    }
    GGML_ASSERT(sl->n_expert == n_expert);

    sl->weights.push_back({ cache, file_idx, offs, nb_expert });

    max_nb_expert = std::max(max_nb_expert, nb_expert);

    return cache;
}

void llama_moe_stream::alloc_bufs(bool no_alloc) {
    // The split issue/wait upload entry points, if this backend has them. They are looked up
    // through the registry because the CUDA backend is a separately loaded module.
    for (const auto & [buft, ctx_ptr] : ctxs) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev == nullptr) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        if (reg == nullptr) {
            continue;
        }
        auto * a = (void (*)(ggml_tensor *, const void *, size_t, size_t))
                   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_async");
        auto * y = (void (*)(void)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_h2d_sync");
        if (host_lock == nullptr) {
            host_lock = (bool (*)(void *, size_t))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_lock");
            host_unlock = (void (*)(void *))
                        ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unlock");
        }
        if (a != nullptr && y != nullptr) {
            h2d_async = a;
            h2d_sync  = y;
            break;
        }
    }

    for (auto & [buft, ctx_ptr] : ctxs) {
        ggml_context * ctx = ctx_ptr.get();
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        ggml_backend_buffer_t buf;
        if (no_alloc) {
            buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = buf;
            }
        } else {
            buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
        }
        if (buf == nullptr) {
            throw std::runtime_error(format("unable to allocate %s buffer for MoE expert streaming", ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        bufs.emplace_back(buf);

        LLAMA_LOG_INFO("%s: %12s expert cache size = %8.2f MiB (%u slots per layer)\n",
                __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0, n_slots);
        if (debug) {
            fprintf(stderr, "moe stream: %s cache %.2f MiB, %u slots/layer, slab %zu KiB, io threads %d, admit %u:%u, pinned %d, randacc %d\n",
                    ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf) / 1024.0 / 1024.0,
                    n_slots, max_nb_expert/1024, n_io_threads, admit_lo, admit_hi,
                    (int) use_pinned_staging, (int) use_random_access);
            fprintf(stderr, "moe stream: async upload %s\n",
                    (async_upload && h2d_async != nullptr) ? "on" : "off");
            fflush(stderr);
        }
    }
}

void llama_moe_stream::open_files(const std::vector<std::string> & paths) {
    for (const auto & path : paths) {
        if (path.empty()) {
            throw std::runtime_error("MoE expert streaming requires a file-based model (not a stream/file descriptor)");
        }
    }

    auto open_all = [&](bool direct) {
        files.clear();
        for (const auto & path : paths) {
            files.emplace_back(new llama_file(path.c_str(), "rb", direct));
        }
    };

    open_all(use_direct_io);

#ifdef _WIN32
    // One handle per I/O worker per file. A synchronous Windows file object serializes every
    // ReadFile issued through it, so sharing one handle across the workers pins the drive to
    // queue depth 1 - see the note on h_rand in the header and bench/qd.py for the measurement.
    auto open_extra = [&](DWORD flags, std::vector<std::vector<void *>> & out, const char * what) {
        const size_t n_sets = (size_t) (n_io_threads > 0 ? n_io_threads : 1);
        out.assign(n_sets, std::vector<void *>(paths.size(), nullptr));
        bool ok = true;
        for (size_t w = 0; w < n_sets && ok; w++) {
            for (size_t i = 0; i < paths.size(); i++) {
                const int wlen = MultiByteToWideChar(CP_UTF8, 0, paths[i].c_str(), -1, nullptr, 0);
                std::wstring wpath(wlen > 0 ? wlen - 1 : 0, 0);
                if (wlen > 0) {
                    MultiByteToWideChar(CP_UTF8, 0, paths[i].c_str(), -1, wpath.data(), wlen);
                }
                HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                        OPEN_EXISTING, flags, nullptr);
                if (h == INVALID_HANDLE_VALUE) {
                    LLAMA_LOG_WARN("%s: cannot open %s for %s, falling back\n", __func__, paths[i].c_str(), what);
                    ok = false;
                    break;
                }
                out[w][i] = (void *) h;
            }
        }
        if (!ok) {
            for (auto & per_file : out) {
                for (void * p : per_file) {
                    if (p != nullptr) {
                        CloseHandle((HANDLE) p);
                    }
                }
            }
            out.clear();
            return;
        }
        LLAMA_LOG_INFO("%s: %zu handle sets x %zu files for %s\n", __func__, out.size(), paths.size(), what);
    };

    if (admit_lo > 0 || admit_hi < UINT32_MAX) {
        open_extra(FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, h_nobuf, "page-cache admission");
    }
    if (use_random_access) {
        open_extra(FILE_FLAG_RANDOM_ACCESS, h_rand, "random-access reads");
    }
#endif

    // fall back to buffered when O_DIRECT is unusable: either the open did not honor it (macOS,
    // Windows, unsupported filesystems), or it opened but a probe read fails (some network/overlay
    // filesystems accept the flag then reject aligned reads). reopening is needed because O_DIRECT
    // is a property of the fd. done here, single-threaded, before any worker starts.
    if (use_direct_io) {
        bool ok = !files.empty() && files.front()->has_direct_io();
        if (ok) {
            uint8_t * probe = (uint8_t *) moe_aligned_alloc(MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(probe != nullptr);
            ok = llama_moe_stream_pread(*files.front(), probe, MOE_STREAM_DIRECT_ALIGN, 0, /*direct =*/ true) != nullptr;
            moe_aligned_free(probe);
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: O_DIRECT not usable, falling back to buffered streaming reads\n", __func__);
            use_direct_io = false;
            open_all(false);
        }
    }

    if (use_direct_io) {
        LLAMA_LOG_INFO("%s: MoE expert streaming uses O_DIRECT (page cache bypassed)\n", __func__);
    }

    // one token drives ~one remap per streamed layer, so decaying every 64 tokens is
    //   64 * n_streamed_layers remap calls (computed once here, off the hot path)
    int64_t n_streamed = 0;
    for (const auto & sl : layers) {
        n_streamed += sl != nullptr;
    }
    hot_decay_interval = MOE_STREAM_HOT_DECAY_TOKENS * n_streamed;

    if (const char * e = std::getenv("LLAMA_MOE_STREAM_HOT")) {
        hot_path = e;
        open_hot_file();
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_HEAT")) {
        heat_path = e;
    }
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_WARM_GB")) {
        warm_extra_gb = atof(e);
    }
    // Drop the loader's footprint from the working set.
    //
    // The non-expert weights (4.21 GiB here) are read through the mmap at load, copied to VRAM
    // and never touched again, but they stay in this process's working set as active pages, so
    // the page cache - which is the only L2 the expert stream has - is that much smaller.
    // EmptyWorkingSet moves them to the standby list, where they are ordinary reclaimable cache
    // and the oldest thing on it, so expert slabs get the space instead. Pages that are still
    // wanted come back as soft faults off standby, which cost no I/O.
#ifdef _WIN32
    if (const char * e = std::getenv("LLAMA_MOE_STREAM_TRIM")) {
        if (atoi(e) == 0) {
            goto no_trim;
        }
    }
    {
        PROCESS_MEMORY_COUNTERS before = {}, after = {};
        before.cb = after.cb = sizeof(PROCESS_MEMORY_COUNTERS);
        GetProcessMemoryInfo(GetCurrentProcess(), &before, sizeof(before));
        if (EmptyWorkingSet(GetCurrentProcess())) {
            GetProcessMemoryInfo(GetCurrentProcess(), &after, sizeof(after));
            LLAMA_LOG_INFO("%s: working set trimmed %.2f -> %.2f GiB\n", __func__,
                    before.WorkingSetSize/1073741824.0, after.WorkingSetSize/1073741824.0);
        }
    }
no_trim:;
#endif

    if (!heat_path.empty()) {
        heat_save_every = 256 * n_streamed; // ~256 tokens
        warm_from_heat();
    }
}


// ---------------------------------------------------------------------------
// Heat-ranked host-RAM L2 for streamed expert slabs.
//
// The device cache (L1) is capped by VRAM. Without this, every L1 miss goes to
// the GGUF file. On a consumer NVMe that is ~1.1 GB/s at expert granularity,
// while a host->device copy runs at PCIe speed (~12 GB/s on gen3 x16), so an
// L2 hit replaces a disk read with a copy an order of magnitude faster.
//
// The OS page cache is an accidental L2, but it evicts by LRU over every page
// of the file (including the multi-GiB per-layer embedding table). This tier
// holds expert slabs only and evicts the coldest by decaying access heat.
//
// Enable with LLAMA_MOE_STREAM_L2_GB=<n>. Disabled (0) by default.
// Host-RAM L2 for streamed expert slabs, and the staging buffer at the same time.
//
// The tier only pays off if it adds no copy: a slab is read from the GGUF straight into its arena
// entry, and uploaded to the device from there. An L2 hit is then one DMA out of host RAM, and an
// L2 miss is one read plus that same DMA - exactly what the no-L2 path costs, so the arena is free
// except for the RAM it takes from the OS page cache.
//
// Capacity is the whole game here, and an explicit tier can rank by route hotness where the page
// cache only sees LRU over a 76 GiB file. Enable with LLAMA_MOE_STREAM_L2_GB=<n>, default off.
struct moe_l2_cache {
    struct pool {
        size_t    slab = 0; // bytes per entry, rounded up for sector-aligned reads
        size_t    len  = 0; // useful bytes
        uint32_t  n    = 0;
        uint8_t * base = nullptr;

        std::vector<uint64_t> key;
        std::vector<uint8_t>  valid; // 0 while a reservation is still being read
        std::vector<uint8_t>  ref;   // CLOCK reference bit
        std::vector<uint16_t> pin;   // uploads in flight, never evicted

        std::unordered_map<uint64_t, uint32_t> map;

        uint32_t hand = 0;
        uint32_t used = 0;
    };

    std::mutex            mtx;
    uint8_t *             arena       = nullptr;
    ggml_backend_buffer_t pinned_buf  = nullptr; // non-null when the arena is pinned
    size_t                arena_bytes = 0;
    std::vector<pool> pools;
    uint64_t          hits = 0, misses = 0;
    bool              ready = false;

    static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

    // pinned_buft, when given, makes the arena pinned host memory, so a hit can be uploaded
    // with a direct DMA instead of being copied into the staging buffer first
    void init(const std::vector<size_t> & sizes, ggml_backend_buffer_type_t pinned_buft) {
        std::lock_guard<std::mutex> lk(mtx);
        if (ready) {
            return;
        }
        ready = true;

        const char * e  = getenv("LLAMA_MOE_STREAM_L2_GB");
        const double gb = e ? atof(e) : 0.0;
        if (gb <= 0.0 || sizes.empty()) {
            return;
        }

        // budget whole experts: an expert is only useful with all of its weights resident
        size_t per_expert = 0;
        for (size_t s : sizes) {
            per_expert += align_up(s, MOE_STREAM_DIRECT_ALIGN);
        }
        if (per_expert == 0) {
            return;
        }

        const size_t n_entries = (size_t) (gb * 1024.0*1024.0*1024.0) / per_expert;
        if (n_entries == 0) {
            return;
        }

        arena_bytes = n_entries * per_expert;
        if (pinned_buft != nullptr) {
            pinned_buf = ggml_backend_buft_alloc_buffer(pinned_buft, arena_bytes);
            if (pinned_buf != nullptr) {
                arena = (uint8_t *) ggml_backend_buffer_get_base(pinned_buf);
                if (((uintptr_t) arena) % MOE_STREAM_DIRECT_ALIGN != 0) {
                    ggml_backend_buffer_free(pinned_buf);
                    pinned_buf = nullptr;
                    arena      = nullptr;
                }
            }
        }
        if (arena == nullptr) {
            // WDDM can refuse a pinning this large; a pageable arena still works, it just
            // costs the extra copy
            arena = (uint8_t *) moe_aligned_alloc(arena_bytes);
        }
        if (arena == nullptr) {
            arena_bytes = 0;
            return;
        }

        uint8_t * p = arena;
        pools.resize(sizes.size());
        for (size_t i = 0; i < sizes.size(); i++) {
            auto & pl = pools[i];
            pl.len  = sizes[i];
            pl.slab = align_up(sizes[i], MOE_STREAM_DIRECT_ALIGN);
            pl.n    = (uint32_t) n_entries;
            pl.base = p;
            p      += (size_t) n_entries * pl.slab;
            pl.key  .assign(n_entries, 0);
            pl.valid.assign(n_entries, 0);
            pl.ref  .assign(n_entries, 0);
            pl.pin  .assign(n_entries, 0);
            pl.map.reserve(n_entries * 2);
        }

        LLAMA_LOG_INFO("%s: MoE L2 host cache: %.2f GiB, %zu experts\n",
                __func__, (double) arena_bytes/(1024.0*1024.0*1024.0), n_entries);
        fprintf(stderr, "moe stream: L2 host cache %.2f GiB, %zu experts, %zu pools, %s\n",
                (double) arena_bytes/(1024.0*1024.0*1024.0), n_entries, pools.size(),
                pinned_buf != nullptr ? "pinned (uploads DMA from the arena)" : "pageable");
        fflush(stderr);
    }

    bool enabled()   const { return arena != nullptr; }
    bool is_pinned() const { return pinned_buf != nullptr; }

    pool * pool_for(size_t len) {
        for (auto & pl : pools) {
            if (pl.len == len) {
                return &pl;
            }
        }
        return nullptr;
    }

    // a pinned entry: the slab stays put until release(), so the caller can read into it and
    // upload out of it with the lock dropped
    struct ref_t {
        uint8_t * ptr  = nullptr;
        pool *    pl   = nullptr;
        uint32_t  idx  = 0;
        bool      fill = false; // true when the caller must still read the bytes in
    };

    // resident entry for key, or a reserved empty one to read into
    ref_t acquire(uint64_t key, size_t len) {
        ref_t r;
        if (arena == nullptr) {
            return r;
        }
        std::lock_guard<std::mutex> lk(mtx);
        pool * pl = pool_for(len);
        if (pl == nullptr) {
            return r;
        }

        auto it = pl->map.find(key);
        if (it != pl->map.end()) {
            const uint32_t i = it->second;
            if (!pl->valid[i]) {
                return r; // someone else is still reading it, use the plain path
            }
            pl->ref[i] = 1;
            pl->pin[i]++;
            hits++;
            return { pl->base + (size_t) i*pl->slab, pl, i, false };
        }
        misses++;

        uint32_t idx;
        if (pl->used < pl->n) {
            idx = pl->used++;
        } else {
            // CLOCK: one second chance per entry, then take it
            uint32_t guard = 0;
            for (;; pl->hand = (pl->hand + 1) % pl->n) {
                const uint32_t h = pl->hand;
                if (pl->pin[h] == 0 && pl->valid[h]) {
                    if (pl->ref[h] == 0) {
                        idx = h;
                        pl->hand = (h + 1) % pl->n;
                        break;
                    }
                    pl->ref[h] = 0;
                }
                if (++guard > 4u*pl->n) {
                    return r; // nothing evictable right now
                }
            }
            pl->map.erase(pl->key[idx]);
        }

        pl->key[idx]   = key;
        pl->valid[idx] = 0;
        pl->ref[idx]   = 1;
        pl->pin[idx]   = 1;
        pl->map[key]   = idx;
        return { pl->base + (size_t) idx*pl->slab, pl, idx, true };
    }

    // ok=false on a failed read: drop the reservation so the entry does not serve garbage
    void release(const ref_t & r, bool ok) {
        if (r.pl == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> lk(mtx);
        if (r.fill) {
            if (ok) {
                r.pl->valid[r.idx] = 1;
            } else {
                r.pl->map.erase(r.pl->key[r.idx]);
                r.pl->key[r.idx] = 0;
            }
        }
        r.pl->pin[r.idx]--;
    }

    ~moe_l2_cache() {
        if (arena) {
            if (hits + misses) {
                LLAMA_LOG_INFO("%s: MoE L2: %llu hits / %llu lookups (%.1f%%)\n", __func__,
                        (unsigned long long) hits, (unsigned long long)(hits+misses),
                        100.0*(double)hits/(double)(hits+misses));
            }
            if (pinned_buf != nullptr) {
                ggml_backend_buffer_free(pinned_buf);
            } else {
                moe_aligned_free(arena);
            }
        }
    }
};

static moe_l2_cache & moe_l2() { static moe_l2_cache c; return c; }

static inline uint64_t moe_l2_key(uint16_t file_idx, size_t offs) {
    return ((uint64_t) file_idx << 56) ^ (uint64_t) offs ^ 0x9e3779b97f4a7c15ull;
}

// runs n_jobs over the I/O thread pool, each thread with its own aligned staging buffer
static bool llama_moe_stream_run_jobs(int32_t n_threads, size_t n_jobs, size_t nb_staging,
        const std::function<bool(size_t, uint8_t *)> & job) {
    std::atomic<size_t> next(0);
    std::atomic<bool>   ok(true);

    std::vector<std::thread> pool;
    pool.reserve(n_threads);

    for (int32_t t = 0; t < n_threads; t++) {
        pool.emplace_back([&]() {
            uint8_t * staging = (uint8_t *) moe_aligned_alloc(nb_staging);
            if (staging == nullptr) {
                ok = false;
                return;
            }
            for (size_t i = next++; i < n_jobs && ok; i = next++) {
                if (!job(i, staging)) {
                    ok = false;
                }
            }
            moe_aligned_free(staging);
        });
    }
    for (auto & th : pool) {
        th.join();
    }

    return ok;
}

void llama_moe_stream::pin_partition(uint32_t n_expert_used) {
    // the dynamic pool must hold one wave plus its preload plus the parked pairs
    const uint32_t n_dyn = std::max<uint32_t>(3*n_expert_used, 8);

    const int64_t t_start = ggml_time_us();

    struct job { llama_moe_stream_weight * wt; uint32_t n; };
    std::vector<job> jobs;

    uint32_t n_pinned = 0;
    uint32_t n_expert = 0;

    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr || sl_ptr->n_slots <= n_dyn) {
            continue;
        }
        auto & sl = *sl_ptr;

        sl.n_pinned   = sl.n_slots - n_dyn;
        n_pinned      = sl.n_pinned;
        this->n_pinned = sl.n_pinned;
        n_expert    = sl.n_expert;

        for (auto & wt : sl.weights) {
            jobs.push_back({ &wt, sl.n_pinned });
        }

        for (uint32_t e = 0; e < sl.n_pinned; e++) {
            sl.slot_expert[e]   = e;
            sl.slot_state[e]    = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            sl.slot_last_use[e] = ++sl.use_counter;
            sl.expert_slot[e]   = e;
            sl.seen[e]          = 1;
        }
    }

    const bool ok = llama_moe_stream_run_jobs(n_io_threads, jobs.size(), MOE_STREAM_FILL_CHUNK + 2*MOE_STREAM_DIRECT_ALIGN,
            [&](size_t i, uint8_t * staging) {
        const auto & j = jobs[i];
        const uint32_t g = std::max<uint32_t>(MOE_STREAM_FILL_CHUNK/j.wt->nb_expert, 1);

        for (uint32_t e = 0; e < j.n; e += g) {
            const uint32_t n   = std::min(g, j.n - e);
            const size_t   nb  = (size_t) n*j.wt->nb_expert;
            const size_t   off = (size_t) e*j.wt->nb_expert;

            const uint8_t * src = llama_moe_stream_pread(*files[j.wt->file_idx], staging, nb, j.wt->offs + off, use_direct_io);
            if (src == nullptr) {
                return false;
            }
            ggml_backend_tensor_set(j.wt->cache, src, off, nb);
        }
        return true;
    });

    if (!ok) {
        throw std::runtime_error("MoE expert streaming: failed to load the pinned expert partition");
    }

    LLAMA_LOG_INFO("%s: %u of %u experts resident per layer, %u dynamic slots (%.2f s)\n",
            __func__, n_pinned, n_expert, n_dyn, (ggml_time_us() - t_start)/1e6);
}

void llama_moe_stream::fill_host_mirror() {
    if (ram_budget == 0) {
        return;
    }

    const int64_t t_start = ggml_time_us();

    struct job { llama_moe_stream_weight * wt; uint32_t first; uint32_t last; uint8_t * dst; };
    std::vector<job> jobs;

    size_t   left       = ram_budget;
    uint32_t n_layers   = 0;
    size_t   n_mirrored = 0;

    for (auto & sl_ptr : layers) {
        if (sl_ptr == nullptr) {
            continue;
        }
        auto & sl = *sl_ptr;

        const uint32_t n_host = sl.n_expert - sl.n_pinned;
        if (n_host == 0) {
            continue;
        }

        size_t nb_layer = 0;
        for (const auto & wt : sl.weights) {
            nb_layer += (size_t) n_host*wt.nb_expert;
        }
        if (nb_layer > left) {
            break;
        }

        // the mirror feeds device copies, so it lives in the backend host buffer to keep the DMA direct
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(ggml_backend_buft_get_device(ggml_backend_buffer_get_type(sl.weights[0].cache->buffer)));
        ggml_backend_buffer_t buf = buft ? ggml_backend_buft_alloc_buffer(buft, nb_layer) : nullptr;
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: host mirror allocation failed at layer %d, mirroring stops here\n", __func__, sl.il);
            break;
        }
        host_bufs.emplace_back(buf);

        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf);
        for (auto & wt : sl.weights) {
            jobs.push_back({ &wt, sl.n_pinned, sl.n_expert, base });
            wt.host       = base;
            wt.host_first = sl.n_pinned;
            base         += (size_t) n_host*wt.nb_expert;
        }

        left       -= nb_layer;
        n_mirrored += nb_layer;
        n_layers++;
    }

    const bool ok = llama_moe_stream_run_jobs(n_io_threads, jobs.size(), MOE_STREAM_FILL_CHUNK + 2*MOE_STREAM_DIRECT_ALIGN,
            [&](size_t i, uint8_t * staging) {
        const auto & j = jobs[i];
        const uint32_t g = std::max<uint32_t>(MOE_STREAM_FILL_CHUNK/j.wt->nb_expert, 1);

        for (uint32_t e = j.first; e < j.last; e += g) {
            const uint32_t n   = std::min(g, j.last - e);
            const size_t   nb  = (size_t) n*j.wt->nb_expert;

            const uint8_t * src = llama_moe_stream_pread(*files[j.wt->file_idx], staging, nb, j.wt->offs + (size_t) e*j.wt->nb_expert, use_direct_io);
            if (src == nullptr) {
                return false;
            }
            memcpy(j.dst + (size_t) (e - j.first)*j.wt->nb_expert, src, nb);
        }
        return true;
    });

    if (!ok) {
        throw std::runtime_error("MoE expert streaming: failed to fill the expert host mirror");
    }

    uint32_t n_streamed = 0;
    for (const auto & sl_ptr : layers) {
        if (sl_ptr != nullptr && sl_ptr->n_expert > sl_ptr->n_pinned) {
            n_streamed++;
        }
    }

    LLAMA_LOG_INFO("%s: expert host mirror = %.2f GiB over %u layers (%.2f s)\n",
            __func__, n_mirrored / 1024.0 / 1024.0 / 1024.0, n_layers, (ggml_time_us() - t_start)/1e6);
    if (n_layers < n_streamed) {
        LLAMA_LOG_INFO("%s: %u of %u streamed layers are unmirrored, their misses read the model file\n",
                __func__, n_streamed - n_layers, n_streamed);
    }
}

void llama_moe_stream::start_workers_locked() {
    if (workers_started) {
        return;
    }
    workers_started = true;
    if (async_upload && init_staging_pool()) {
        uploader = std::thread([this]() { uploader_loop(); });
    } else {
        free_staging_pool();
    }
    workers.reserve(n_io_threads);
    for (int32_t i = 0; i < n_io_threads; i++) {
        workers.emplace_back([this, i]() { worker_loop(i); });
    }
}

// I/O worker: drains a batch of reserved loads, uploads their expert slab(s) into the cache
// slots, and marks the slots RESIDENT (or flags load_failed); stale/duplicate items are skipped.
// Mirror slabs stream async on a private per-device backend with a single stream sync per batch,
// so the copies pipeline back to back on the bus; file slabs go through the staging buffer and
// stay synchronous because the buffer is reused per slab
void llama_moe_stream::worker_loop(int32_t wid) {
    // staging buffer (same as your target already has)
    uint8_t * staging = (uint8_t *) moe_aligned_alloc(
        max_nb_expert + 2 * MOE_STREAM_DIRECT_ALIGN);
    GGML_ASSERT(staging != nullptr);

    std::vector<std::pair<ggml_backend_dev_t, ggml_backend_t>> backends;
    auto backend_for = [&](ggml_backend_buffer_t buf) -> ggml_backend_t {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        ggml_backend_dev_t         dev  = ggml_backend_buft_get_device(buft);
        if (dev == nullptr || ggml_backend_dev_buffer_type(dev) != buft) {
            return nullptr;
        }
        for (const auto & b : backends) {
            if (b.first == dev) {
                return b.second;
            }
        }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        backends.emplace_back(dev, be);
        return be;
    };

    std::vector<llama_moe_stream_work> batch;
    std::vector<uint8_t>               batch_ok;

    std::unique_lock<std::mutex> lk(mtx);


    while (!q_demand.empty()) {
        // --- collect batch under the lock ---
        while (!q_demand.empty()) {
            llama_moe_stream_work w = q_demand.front();
            q_demand.pop_front();

            auto & sl   = *w.sl;
            const int32_t  w0  = w.widx < 0 ? 0 : w.widx;
            const int32_t  w1  = w.widx < 0 ? (int32_t) sl.weights.size() : w.widx + 1;
            const uint32_t bit = w.widx < 0 ? sl.weights_mask() : 1u << w.widx;

            if (w.gen != sl.slot_gen[w.slot] ||
                sl.slot_state[w.slot] != LLAMA_MOE_STREAM_SLOT_LOADING ||
                sl.slot_expert[w.slot] != w.expert ||
                (sl.slot_claimed[w.slot] & bit) != 0 ||
                (sl.slot_done[w.slot] & bit) != 0) {
                continue;
            }
            sl.slot_claimed[w.slot] |= bit;
            batch.push_back(w);
        }
        if (batch.empty()) {
            continue;
        }

        lk.unlock();

        // --- process the batch (no lock held) ---
        batch_ok.assign(batch.size(), 1);

        for (size_t k = 0; k < batch.size(); k++) {
            const auto & w  = batch[k];
            const auto & sl = *w.sl;
            const int32_t w0 = w.widx < 0 ? 0 : w.widx;
            const int32_t w1 = w.widx < 0 ? (int32_t) sl.weights.size() : w.widx + 1;

            for (int32_t wi = w0; wi < w1; wi++) {
                const auto & wt = sl.weights[wi];
                const size_t offs_slot = (size_t) w.slot * wt.nb_expert;
                const size_t eoffs     = wt.offs + (size_t) w.expert * wt.nb_expert;

                // host mirror (unchanged from your target)
                if (wt.host != nullptr && (uint32_t) w.expert >= wt.host_first) {
                    const uint8_t * data = wt.host +
                        (size_t)(w.expert - wt.host_first) * wt.nb_expert;
                    ggml_backend_t be = backend_for(wt.cache->buffer);
                    if (be != nullptr) {
                        ggml_backend_tensor_set_async(be, wt.cache, data, offs_slot, wt.nb_expert);
                    } else {
                        ggml_backend_tensor_set(wt.cache, data, offs_slot, wt.nb_expert);
                    }
                    continue;
                }

                // ---- Windows I/O: pick the right per-worker handle ----
                const uint8_t * data = nullptr;
#ifdef _WIN32
                const bool in_band = w.heat >= admit_lo && w.heat <= admit_hi;

                // outside the admission band → bypass the page cache entirely
                void * h_nb = (!in_band && !h_nobuf.empty())
                    ? h_nobuf[one_handle ? 0 : wid][wt.file_idx]
                    : nullptr;

                if (h_nb != nullptr) {
                    data = llama_moe_stream_pread_nb(
                        h_nb, staging, wt.nb_expert, eoffs);
                } else if (!h_rand.empty() && !serial_io) {
                    // buffered but no sequential heuristics, positional read
                    data = llama_moe_stream_win_pread(
                        h_rand[one_handle ? 0 : wid][wt.file_idx],
                        staging, wt.nb_expert, eoffs) ? staging : nullptr;
                } else {
                    // fallback: the new llama_moe_stream_pread already uses
                    // ReadFile + OVERLAPPED internally, so it is still a
                    // true positional read (no seek, no global mutex)
                    data = llama_moe_stream_pread(
                        *files[wt.file_idx], staging, wt.nb_expert, eoffs,
                        use_direct_io, serial_io);
                }
#else
                data = llama_moe_stream_pread(
                    *files[wt.file_idx], staging, wt.nb_expert, eoffs,
                    use_direct_io, serial_io);
#endif

                if (data == nullptr) {
                    batch_ok[k] = 0;
                    break;
                }
                ggml_backend_tensor_set(wt.cache, data, offs_slot, wt.nb_expert);
            }
        }

        // sync backends (same as your target)
        for (const auto & b : backends) {
            if (b.second != nullptr) {
                ggml_backend_synchronize(b.second);
            }
        }

        // --- update state under the lock ---
        lk.lock();

        for (size_t k = 0; k < batch.size(); k++) {
            const auto & w  = batch[k];
            auto &       sl = *w.sl;
            const uint32_t bit = w.widx < 0 ? sl.weights_mask() : 1u << w.widx;

            sl.slot_claimed[w.slot] &= ~bit;

            if (!batch_ok[k]) {
                load_failed = true;
            } else {
                sl.slot_done[w.slot] |= bit;
                if (sl.slot_done[w.slot] == sl.weights_mask()) {
                    sl.slot_state[w.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
                }
            }
        }
        cv_done.notify_all();
    }

    lk.unlock();

    // cleanup: same as your target, plus the new staging_buf if you added it
    if (staging_buf != nullptr) {
        ggml_backend_buffer_free(staging_buf);
    } else {
        moe_aligned_free(staging);
    }
}

// least valuable evictable slot: empty first, then coldest resident (min route hotness, oldest use
// as tiebreak); LOADING and keep slots are never candidates. returns -1 when no candidate exists
int32_t llama_moe_stream::pick_victim_locked(llama_moe_stream_layer & sl, const uint8_t * keep) const {
    int32_t v = -1;

    for (uint32_t s = sl.n_pinned; s < sl.n_slots; s++) {
        if ((keep && keep[s]) || sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
            continue;
        }
        if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_EMPTY) {
            return s;
        }
        if (v < 0) {
            v = s;
            continue;
        }
        const uint32_t hs = sl.route_hotness[sl.slot_expert[s]];
        const uint32_t hv = sl.route_hotness[sl.slot_expert[v]];
        if (hs < hv || (hs == hv && sl.slot_last_use[s] < sl.slot_last_use[v])) {
            v = s;
        }
    }

    return v;
}

// bind expert -> slot and mark it LOADING: evict the slot's prior occupant, bump slot_gen (so any
// in-flight load for the old occupant is recognized as stale), and update the expert_slot index
void llama_moe_stream::reserve_slot_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    if (sl.slot_expert[slot] >= 0) {
        if (debug) {
            LLAMA_LOG_DEBUG("%s: layer %d: evict expert %d from slot %d\n", __func__, sl.il, sl.slot_expert[slot], slot);
        }
        sl.expert_slot.erase(sl.slot_expert[slot]);
    }

    sl.slot_expert[slot]  = expert;
    sl.slot_state[slot]   = LLAMA_MOE_STREAM_SLOT_LOADING;
    sl.slot_done[slot]    = 0;
    sl.slot_claimed[slot] = 0;
    sl.slot_gen[slot]++;
    sl.slot_last_use[slot] = ++sl.use_counter;
    sl.expert_slot[expert] = slot;
    sl.seen[expert] = 1;
}

// windowed counters since the last line, so a warming run and a steady-state run are told apart
void llama_moe_stream::print_stats_delta() {
    const int64_t calls = stats.n_calls - dbg_last_call;
    if (dbg_every <= 0 || calls < dbg_every) {
        return;
    }
    dbg_last_call = stats.n_calls;

    const int64_t hit   = stats.n_hit       - dbg_prev.hit;
    const int64_t miss  = stats.n_miss      - dbg_prev.miss;
    const int64_t cold  = stats.n_miss_cold - dbg_prev.cold;
    const int64_t stall = stats.t_stall_us  - dbg_prev.stall;
    const int64_t nobuf = stats.n_unbuffered- dbg_prev.nobuf;
    GGML_UNUSED(nobuf);
    const int64_t rd    = stats.t_read_us   - dbg_prev.read;
    const int64_t up    = stats.t_upload_us - dbg_prev.up;
    const int64_t fast  = stats.n_fast      - dbg_prev.fast;
    const int64_t med   = stats.n_med       - dbg_prev.med;
    const int64_t slow  = stats.n_slow      - dbg_prev.slow;
    const int64_t rmp   = stats.t_remap_us  - dbg_prev.remap;
    dbg_prev = { stats.n_hit, stats.n_miss, stats.n_miss_cold, stats.t_stall_us,
                 stats.n_buffered, stats.n_unbuffered, stats.t_read_us, stats.t_upload_us,
                 stats.n_fast, stats.n_med, stats.n_slow, stats.t_remap_us };

    const int64_t tok = calls/(int64_t) std::max<size_t>(1, std::count_if(layers.begin(), layers.end(),
                [](const std::unique_ptr<llama_moe_stream_layer> & l) { return l != nullptr; }));

    // the library log callback does not reach llama-server's log file, so write to stderr
    fprintf(stderr, "moe stream: %4" PRId64 " tok | L1 hit %5.1f%% | miss %5.1f/tok (%4" PRId64 " cold)"
                    " | remap %6.1f | stall %6.1f | read %6.1f | up %6.1f ms/tok | src %5.1f/%5.1f/%5.1f f/m/s\n",
            tok, 100.0*(double) hit/(double) std::max<int64_t>(1, hit+miss),
            (double) miss/(double) std::max<int64_t>(1, tok), cold,
            rmp   /1000.0/(double) std::max<int64_t>(1, tok),
            stall /1000.0/(double) std::max<int64_t>(1, tok),
            rd    /1000.0/(double) std::max<int64_t>(1, tok),
            up    /1000.0/(double) std::max<int64_t>(1, tok),
            (double) fast/(double) std::max<int64_t>(1, tok),
            (double) med /(double) std::max<int64_t>(1, tok),
            (double) slow/(double) std::max<int64_t>(1, tok));
    if (moe_l2().arena != nullptr) {
        const uint64_t h2 = moe_l2().hits, m2 = moe_l2().misses;
        fprintf(stderr, "moe stream: L2 hit %5.1f%% (%llu / %llu lifetime)\n",
                100.0*(double) h2/(double) std::max<uint64_t>(1, h2+m2),
                (unsigned long long) h2, (unsigned long long)(h2+m2));
    }
    fflush(stderr);
}

// A streamed slab can be uploaded straight from the mapped file, which skips the kernel copy a
// buffered read makes into staging. The offsets come from the loader, so compare one slab read
// both ways before trusting them - a wrong mapping would quietly upload wrong weights.
void llama_moe_stream::set_mappings(const llama_mmaps & mappings) {
#ifndef _WIN32
    // only Windows keeps the whole view mapped; elsewhere the loader really unmaps the fragments
    // it did not load, and the streamed experts are among them
    GGML_UNUSED(mappings);
    return;
#else
    if (!use_mmap_copy || mappings.empty() || use_direct_io) {
        return;
    }

    map_addr.assign(files.size(), nullptr);
    map_size.assign(files.size(), 0);
    for (size_t i = 0; i < files.size() && i < mappings.size(); i++) {
        if (mappings[i]) {
            map_addr[i] = (const uint8_t *) mappings[i]->addr();
            map_size[i] = mappings[i]->size();
        }
    }

    const llama_moe_stream_weight * probe = nullptr;
    for (const auto & sl : layers) {
        if (sl && !sl->weights.empty()) {
            probe = &sl->weights.front();
            break;
        }
    }

    bool ok = probe != nullptr && probe->file_idx < map_addr.size() && map_addr[probe->file_idx] != nullptr;
    if (ok) {
        const size_t len = std::min<size_t>(probe->nb_expert, 64*1024);
        ok = probe->offs + len <= map_size[probe->file_idx];
        if (ok) {
            uint8_t * tmp = (uint8_t *) moe_aligned_alloc(len + 2*MOE_STREAM_DIRECT_ALIGN);
            GGML_ASSERT(tmp != nullptr);
            const uint8_t * via_read = llama_moe_stream_pread(*files[probe->file_idx], tmp, len, probe->offs, false);
            ok = via_read != nullptr && memcmp(via_read, map_addr[probe->file_idx] + probe->offs, len) == 0;
            moe_aligned_free(tmp);
        }
    }

    if (!ok) {
        LLAMA_LOG_WARN("%s: mapped slab does not match a read, uploading from staging instead\n", __func__);
        map_addr.clear();
        map_size.clear();
    }

    if (debug) {
        fprintf(stderr, "moe stream: mmap upload %s\n", map_addr.empty() ? "off" : "on");
        fflush(stderr);
    }
#endif
}

std::vector<size_t> llama_moe_stream::slab_sizes() const {
    std::vector<size_t> out;
    for (const auto & sl : layers) {
        if (!sl) {
            continue;
        }
        for (const auto & wt : sl->weights) {
            if (std::find(out.begin(), out.end(), wt.nb_expert) == out.end()) {
                out.push_back(wt.nb_expert);
            }
        }
        break; // every streamed layer has the same weight shapes
    }
    return out;
}

ggml_backend_buffer_type_t llama_moe_stream::pinned_buft() const {
    for (const auto & [buft, ctx] : ctxs) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev == nullptr) {
            continue;
        }
        if (auto * hb = ggml_backend_dev_host_buffer_type(dev)) {
            return hb;
        }
    }
    return nullptr;
}

size_t llama_moe_stream::size_bufs() const {
    size_t size = 0;
    for (const auto & buf : bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }
    return size;
}

void llama_moe_stream::print_stats() const {
    std::lock_guard<std::mutex> lock(mtx);

    const int64_t n_touched = stats.n_hit + stats.n_miss;
    LLAMA_LOG_INFO("%s: moe stream: remap calls = %" PRId64 ", expert hits = %" PRId64 ", misses = %" PRId64 " (%" PRId64 " cold), hit rate = %.2f%%\n",
            __func__, stats.n_calls, stats.n_hit, stats.n_miss, stats.n_miss_cold,
            n_touched > 0 ? 100.0*stats.n_hit/n_touched : 0.0);
    LLAMA_LOG_INFO("%s: moe stream: load stall = %.2f ms total (%.3f ms per remap call)\n",
            __func__, stats.t_stall_us/1000.0, stats.n_calls > 0 ? stats.t_stall_us/1000.0/stats.n_calls : 0.0);
    if (stats.n_wave_calls > 0) {
        LLAMA_LOG_INFO("%s: moe stream: waves = %" PRId64 " (%" PRId64 " non-empty), preloads issued = %" PRId64 " (ready on arrival = %" PRId64 "), wave stall = %.2f ms\n",
                __func__, stats.n_wave_calls, stats.n_waves_run, stats.n_preload_issued, stats.n_preload_ready, stats.t_stall_wave_us/1000.0);
    }
}

// custom-op callback (single-threaded on ith 0): given the router's expert ids, ensure every touched
// expert is resident - reserving cache slots and demand-loading misses, stalling until they commit -
// then rewrite each id to its cache slot. this only relabels ids, so the same experts are computed
// in the same order; the result matches a non-streamed run (bit-exact when both paths use the same
// kernels, as on CUDA; a CPU build that repacks the non-streamed weights can differ in the last bits).
void llama_moe_stream_remap(ggml_tensor * dst, const ggml_tensor * a, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * sl  = (llama_moe_stream_layer *) userdata;
    auto * mgr = sl->mgr;

    const int64_t t_remap0 = ggml_time_us();

    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_are_same_shape(a, dst));

    const int64_t n = ggml_nelements(a);

    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->stats.n_calls++;
    mgr->start_workers_locked();

    // distinct experts touched by this ubatch, in first-use order
    sl->touched.assign(sl->n_expert, 0);
    sl->uniq.clear();
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl->n_expert);
        if (!sl->touched[e]) {
            sl->touched[e] = 1;
            sl->uniq.push_back(e);
        }
    }

    if (sl->uniq.size() > sl->n_slots) {
        GGML_ABORT("MoE expert streaming: layer %d needs %zu distinct experts but the cache has only %u slots; "
                   "increase --moe-stream-cache or reduce the ubatch size (-ub)",
                sl->il, sl->uniq.size(), sl->n_slots);
    }

    if (mgr->trace != nullptr) {
        const int32_t hdr[2] = { sl->il, (int32_t) sl->uniq.size() };
        fwrite(hdr, sizeof(int32_t), 2, mgr->trace);
        fwrite(sl->uniq.data(), sizeof(int32_t), sl->uniq.size(), mgr->trace);
    }

    // route hotness for eviction; halved periodically so a formerly-hot expert ages out
    for (const int32_t e : sl->uniq) {
        sat_inc(sl->route_hotness[e]);
        sat_inc(sl->route_total[e]);
    }
    if (mgr->hot_decay_interval > 0 && mgr->stats.n_calls % mgr->hot_decay_interval == 0) {
        for (auto & sl2 : mgr->layers) {
            if (sl2) {
                for (auto & h : sl2->route_hotness) {
                    h >>= 1;
                }
            }
        }
    }

    // Ask the OS for every slab this call will miss on, in one batched call, before any worker
    // starts uploading. The upload reads the mapped file, so a slab still on disk would otherwise
    // be faulted in page by page while a worker blocks on it; one PrefetchVirtualMemory turns that
    // into concurrent large reads. Residency can change while the lock is dropped - this only
    // changes when the I/O starts, never which experts get computed.
    if (!mgr->map_addr.empty()) {
        mgr->pf_ranges.clear();
        for (const int32_t e : sl->uniq) {
            if (sl->expert_slot.find(e) != sl->expert_slot.end()) {
                continue;
            }
            for (const auto & wt : sl->weights) {
                const uint8_t * base = mgr->map_addr[wt.file_idx];
                if (base != nullptr) {
                    mgr->pf_ranges.push_back({ (void *) (base + wt.offs + (size_t) e*wt.nb_expert), wt.nb_expert });
                }
            }
        }
        if (!mgr->pf_ranges.empty()) {
            lk.unlock();
            llama_prefetch(mgr->pf_ranges);
            lk.lock();
        }
    }

    // MEASUREMENT ONLY. Maps every requested expert onto whatever is already in slot i and
    // never loads anything, so a run measures the graph and GPU time with the expert stall
    // removed. The output is garbage by construction - this exists to size the floor that no
    // amount of I/O work can get under. LLAMA_MOE_STREAM_NOWAIT=1.
    static const bool nowait = std::getenv("LLAMA_MOE_STREAM_NOWAIT") != nullptr;
    if (nowait) {
        for (int64_t i = 0; i < n; i++) {
            out[i] = (int32_t) (ids[i] % (int32_t) sl->n_slots);
        }
        mgr->stats.t_remap_us += ggml_time_us() - t_remap0;
        return;
    }

    // classify the touched experts; reserve and enqueue demand loads in deterministic order
    std::fill(sl->keep.begin(), sl->keep.end(), 0);
    sl->demand_slots.clear();

    bool waited = false;
    for (const int32_t e : sl->uniq) {
        const auto it = sl->expert_slot.find(e);
        if (it != sl->expert_slot.end()) {
            const int32_t s = it->second;
            if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                mgr->enqueue_weights_locked(*sl, e, s);
                waited = true;
            }
            mgr->stats.n_hit++;
            sl->keep[s] = 1;
            sl->demand_slots.push_back(s);
        } else {
            int32_t v;
            while ((v = mgr->pick_victim_locked(*sl, sl->keep.data())) < 0) {
                // every allowed slot is loading; wait for a commit and retry
                mgr->cv_done.wait(lk);
                if (mgr->load_failed) {
                    GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                }
            }
            if (!sl->seen[e]) {
                mgr->stats.n_miss_cold++;
            }
            mgr->reserve_slot_locked(*sl, e, v);
            mgr->enqueue_weights_locked(*sl, e, v);
            mgr->stats.n_miss++;
            waited = true;
            sl->keep[v] = 1;
            sl->demand_slots.push_back(v);
        }
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
        mgr->cv_done.wait(lk, [&]{
            if (mgr->load_failed) {
                return true;
            }
            for (const int32_t s : sl->demand_slots) {
                if (sl->slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (mgr->load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
        mgr->stats.t_stall_us += ggml_time_us() - t0;
    }

    for (int64_t i = 0; i < n; i++) {
        const int32_t s = sl->expert_slot.at(ids[i]);
        sl->slot_last_use[s] = ++sl->use_counter;
        out[i] = s;
    }

    mgr->stats.t_remap_us += ggml_time_us() - t_remap0;

    if (mgr->heat_save_every > 0 && mgr->stats.n_calls - mgr->heat_last_save >= mgr->heat_save_every) {
        mgr->heat_last_save = mgr->stats.n_calls;
        mgr->save_heat();
    }

    mgr->print_stats_delta();
}

// stable per-wave userdata; grows lazily and records the per-wave expert capacity (set at build)
llama_moe_stream_wave * llama_moe_stream_layer::wave_userdata(int32_t wave, uint32_t capacity) {
    GGML_ASSERT(capacity >= 1 && capacity <= n_slots);
    plan_capacity = capacity;
    while ((size_t) wave >= wave_ud.size()) {
        auto ud = std::make_unique<llama_moe_stream_wave>();
        ud->sl   = this;
        ud->wave = (int32_t) wave_ud.size();
        wave_ud.push_back(std::move(ud));
    }
    return wave_ud[wave].get();
}

// wave 0 of a ubatch: record the distinct touched experts (sl.uniq, first-use order) and split them
// into consecutive groups of plan_capacity, one group per wave (sl.expert_wave[e] = e's wave)
void llama_moe_stream::plan_waves_locked(llama_moe_stream_layer & sl, const int32_t * ids, int64_t n) {
    stats.n_calls++;
    start_workers_locked();

    sl.touched.assign(sl.n_expert, 0);
    sl.uniq.clear();
    sl.expert_wave.assign(sl.n_expert, 0xff);
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ids[i];
        GGML_ASSERT(e >= 0 && (uint32_t) e < sl.n_expert);
        if (sl.touched[e]) {
            continue;
        }
        sl.touched[e] = 1;
        if ((uint32_t) e < sl.n_pinned) {
            sl.expert_wave[e] = 0; // permanently resident, rides in the first wave at no slot cost
        } else {
            sl.uniq.push_back(e);
        }
    }

    GGML_ASSERT(sl.plan_capacity > 0);
    for (size_t i = 0; i < sl.uniq.size(); i++) {
        GGML_ASSERT(i/sl.plan_capacity < 0xff);
        sl.expert_wave[sl.uniq[i]] = (uint8_t) (i/sl.plan_capacity);
    }
    sl.plan_n_waves   = std::max<uint32_t>((uint32_t) ((sl.uniq.size() + sl.plan_capacity - 1)/sl.plan_capacity), 1);
    sl.plan_next_wave = 0;
}

// make wave w's expert slice (uniq[w*cap .. +count)) resident, waiting for its loads, and best-effort
// preload the next wave so its loads overlap this wave's compute. leaves sl.demand_slots = this wave's
// slots and sl.plan_pool = the resident parking pool (>= n_ids slots) the emit draws masked pairs from
void llama_moe_stream::stage_wave_locked(std::unique_lock<std::mutex> & lk, llama_moe_stream_layer & sl, int32_t w, uint32_t n_ids) {
    const size_t first = (size_t) w*sl.plan_capacity;
    const size_t count = first < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - first) : 0;

    std::fill(sl.keep.begin(), sl.keep.end(), 0);
    sl.demand_slots.clear();

    // a small final wave has fewer than n_ids own slots; borrow the rest from the previous wave's
    //   pool so every token row has n_ids distinct resident parking slots for its masked pairs
    std::vector<int32_t> borrowed;
    if (count < n_ids) {
        const size_t need = n_ids - count;
        if (sl.n_pinned >= need) {
            for (size_t i = 0; i < need; i++) {
                borrowed.push_back((int32_t) i);
            }
        } else {
            GGML_ASSERT(sl.plan_pool.size() >= need);
            for (size_t i = 0; i < need; i++) {
                borrowed.push_back(sl.plan_pool[i]);
                sl.keep[sl.plan_pool[i]] = 1; // parking slots must survive this wave's loads
            }
        }
    }

    // protect the next wave's already-resident experts so this wave's victims do not evict them
    const size_t nfirst = first + sl.plan_capacity;
    const size_t ncount = nfirst < sl.uniq.size() ? std::min<size_t>(sl.plan_capacity, sl.uniq.size() - nfirst) : 0;
    for (size_t i = nfirst; i < nfirst + ncount; i++) {
        const auto it = sl.expert_slot.find(sl.uniq[i]);
        if (it != sl.expert_slot.end()) {
            sl.keep[it->second] = 1;
        }
    }

    // reserve and demand-load this wave's experts (per-expert, same path as the decode remap)
    bool waited = false;
    if (count > 0) {
        stats.n_waves_run++;
        for (size_t i = first; i < first + count; i++) {
            const int32_t e  = sl.uniq[i];
            const auto    it = sl.expert_slot.find(e);
            if (it != sl.expert_slot.end()) {
                // already in the cache (resident, or still loading from the previous wave's preload)
                const int32_t s = it->second;
                if (sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                    enqueue_weights_locked(sl, e, s); // promote to demand, wait for it
                    waited = true;
                } else {
                    stats.n_preload_ready++; // resident from the previous wave's preload
                }
                stats.n_hit++;
                sl.keep[s] = 1;
                sl.demand_slots.push_back(s);
            } else {
                // miss: evict a non-kept slot and queue the load
                int32_t v;
                while ((v = pick_victim_locked(sl, sl.keep.data())) < 0) {
                    cv_done.wait(lk);
                    if (load_failed) {
                        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
                    }
                }
                if (!sl.seen[e]) {
                    stats.n_miss_cold++;
                }
                reserve_slot_locked(sl, e, v);
                enqueue_weights_locked(sl, e, v);
                stats.n_miss++;
                waited = true;
                sl.keep[v] = 1;
                sl.demand_slots.push_back(v);
            }
        }
    }

    // best-effort preload of the next wave so its loads overlap this wave's compute; never waits,
    //   whatever cannot be reserved now simply becomes the next wave's demand load
    if (std::getenv("LLAMA_MOE_STREAM_NO_PRELOAD") == nullptr) {
        for (size_t i = nfirst; i < nfirst + ncount; i++) {
            const int32_t e = sl.uniq[i];
            if (sl.expert_slot.find(e) != sl.expert_slot.end()) {
                continue;
            }
            const int32_t v = pick_victim_locked(sl, sl.keep.data());
            if (v < 0) {
                continue;
            }
            if (!sl.seen[e]) {
                stats.n_miss_cold++;
            }
            reserve_slot_locked(sl, e, v);
            sl.keep[v] = 1;
            enqueue_weights_locked(sl, e, v);
            stats.n_preload_issued++;
        }
    }

    if (waited) {
        const int64_t t0 = ggml_time_us();
        cv_done.wait(lk, [&]{
            if (load_failed) {
                return true;
            }
            for (const int32_t s : sl.demand_slots) {
                if (sl.slot_state[s] != LLAMA_MOE_STREAM_SLOT_RESIDENT) {
                    return false;
                }
            }
            return true;
        });
        if (load_failed) {
            GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
        }
        stats.t_stall_wave_us += ggml_time_us() - t0;
    }

    // parking pool: this wave's own resident slots plus the borrowed ones (all keep-protected;
    //   the next same-layer reservation is ordered after this wave's GEMMs by the graph)
    sl.plan_pool = sl.demand_slots;
    sl.plan_pool.insert(sl.plan_pool.end(), borrowed.begin(), borrowed.end());
    GGML_ASSERT(sl.plan_pool.size() >= n_ids);
}

// write out[i] = the cache slot the GEMM should index for each (token, expert) pair of wave w, one
// token row at a time: pairs whose expert is in this wave get its real slot; the rest park on distinct
// resident pool slots (pool_used prevents a repeat within the row, required by the Metal kernel)
void llama_moe_stream::emit_wave_slots(llama_moe_stream_layer & sl, const int32_t * ids, int32_t * out,
        int32_t w, uint32_t n_ids, int64_t n_tok) {
    for (int64_t t = 0; t < n_tok; t++) {
        sl.pool_used.clear();

        // pass 1: pairs whose expert belongs to this wave -> that expert's real (resident) slot
        for (uint32_t kk = 0; kk < n_ids; kk++) {
            const int64_t i = t*n_ids + kk;
            const int32_t e = ids[i];
            GGML_ASSERT(sl.expert_wave[e] != 0xff);
            if (sl.expert_wave[e] == (uint8_t) w) {
                const int32_t s = sl.expert_slot.at(e);
                GGML_ASSERT(sl.slot_state[s] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
                sl.slot_last_use[s] = ++sl.use_counter;
                out[i] = s;
                sl.pool_used.push_back(s);
            }
        }

        // pass 2: the remaining (masked) pairs -> the next pool slot not yet used in this row
        size_t pi = 0;
        for (uint32_t kk = 0; kk < n_ids; kk++) {
            const int64_t i = t*n_ids + kk;
            if (sl.expert_wave[ids[i]] == (uint8_t) w) {
                continue;
            }
            while (std::find(sl.pool_used.begin(), sl.pool_used.end(), sl.plan_pool[pi]) != sl.pool_used.end()) {
                pi++;
                GGML_ASSERT(pi < sl.plan_pool.size());
            }
            GGML_ASSERT(sl.slot_state[sl.plan_pool[pi]] == LLAMA_MOE_STREAM_SLOT_RESIDENT);
            out[i] = sl.plan_pool[pi];
            sl.pool_used.push_back(sl.plan_pool[pi]);
            pi++;
        }
    }
}

// Custom-op callback for one pass of multi-pass prefill. When a ubatch touches more experts than the
// cache holds, build_moe_ffn runs the expert GEMMs in several waves; this runs once per wave (single-
// threaded on ith 0), in wave order. For wave w it makes that wave's expert slice resident (preloading
// the next wave), then writes the slot ids the GEMM indexes - see plan_waves_locked / stage_wave_locked
// / emit_wave_slots. The router's expert choice is untouched, so the output matches a non-streamed run.
void llama_moe_stream_wave_ids(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));
    GGML_ASSERT(dst->data != a->data); // the emit must not clobber the ids other waves read

    const int64_t   n   = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
          int32_t * out = (int32_t *) dst->data;

    std::unique_lock<std::mutex> lk(mgr->mtx);

    if (mgr->load_failed) {
        GGML_ABORT("MoE expert streaming: expert load failed (I/O error)");
    }

    mgr->stats.n_wave_calls++;

    if (w == 0) {
        mgr->plan_waves_locked(*sl, ids, n);
    }
    GGML_ASSERT(sl->plan_next_wave == w); // waves must run in order (enforced by the graph ordering token)

    const uint32_t n_ids = (uint32_t) a->ne[0]; // experts per token (n_expert_used)

    mgr->stage_wave_locked(lk, *sl, w, n_ids); // make this wave resident, preload the next, build the pool
    sl->plan_next_wave = w + 1;

    mgr->emit_wave_slots(*sl, ids, out, w, n_ids, a->ne[1]);
}

// multi-pass prefill: 1.0 for pairs whose expert belongs to wave w, 0.0 otherwise; multiplied into
// this wave's expert GEMM output so the masked-out (parked) pairs contribute nothing to the sum
void llama_moe_stream_wave_mask(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * ud  = (llama_moe_stream_wave *) userdata;
    auto * sl  = ud->sl;
    auto * mgr = sl->mgr;

    const int32_t w = ud->wave;

    const ggml_tensor * a = dst->src[0]; // contiguous selected ids
    GGML_ASSERT(a->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(dst) == ggml_nelements(a));

    const int64_t   n   = ggml_nelements(a);
    const int32_t * ids = (const int32_t *) a->data;
          float   * out = (float *) dst->data;

    std::lock_guard<std::mutex> lock(mgr->mtx);

    GGML_ASSERT(sl->plan_next_wave > w); // this wave's ids op has already run

    for (int64_t i = 0; i < n; i++) {
        out[i] = sl->expert_wave[ids[i]] == (uint8_t) w ? 1.0f : 0.0f;
    }
}

// Ranked expert ids per layer. Text so it can be inspected and hand-edited; it is tiny
// (a few hundred KiB) and written once at shutdown.
void llama_moe_stream::save_heat() const {
    if (heat_path.empty()) {
        return;
    }
    // write-then-rename: a kill partway through a save must not leave a truncated ranking
    const std::string tmp = heat_path + ".tmp";
    FILE * f = fopen(tmp.c_str(), "w");
    if (f == nullptr) {
        LLAMA_LOG_WARN("%s: cannot write expert heat to %s\n", __func__, tmp.c_str());
        return;
    }
    fprintf(f, "moe_heat 2\n");

    std::vector<int32_t> order;
    for (size_t il = 0; il < layers.size(); il++) {
        const auto & sl = layers[il];
        if (!sl) {
            continue;
        }
        order.resize(sl->n_expert);
        for (uint32_t e = 0; e < sl->n_expert; e++) {
            order[e] = (int32_t) e;
        }
        // ranked by the undecayed count: the warm order should be "most used", not "most
        // recently used", and the decayed value drops rare-but-real experts to 0, which is
        // what capped how deep a page-cache warm could go.
        std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
            if (sl->route_total[a] != sl->route_total[b]) {
                return sl->route_total[a] > sl->route_total[b];
            }
            return sl->route_hotness[a] > sl->route_hotness[b];
        });

        size_t n = 0;
        while (n < order.size() && sl->route_total[order[n]] > 0) {
            n++;
        }
        fprintf(f, "L %zu %zu\n", il, n);
        for (size_t i = 0; i < n; i++) {
            fprintf(f, "%d %u %u\n", order[i], sl->route_hotness[order[i]], sl->route_total[order[i]]);
        }
    }
    fclose(f);

    std::remove(heat_path.c_str()); // rename does not replace on Windows
    if (std::rename(tmp.c_str(), heat_path.c_str()) != 0) {
        LLAMA_LOG_WARN("%s: cannot move %s into place\n", __func__, tmp.c_str());
        return;
    }
    if (debug) {
        fprintf(stderr, "moe stream: wrote expert heat to %s\n", heat_path.c_str());
        fflush(stderr);
    }
}

void llama_moe_stream::free_staging_pool() {
    if (staging_buf != nullptr) {
        ggml_backend_buffer_free(staging_buf);
        staging_buf = nullptr;
    }
    staging_base = nullptr;
    staging_free.clear();
    n_staging = 0;
}

void llama_moe_stream::close_hot_file() {
#ifdef _WIN32
    if (hot_locked && host_unlock != nullptr && hot_base != nullptr) {
        host_unlock(hot_base);
    }
    if (hot_base != nullptr) {
        UnmapViewOfFile(hot_base);
    }
    if (hot_map != nullptr) {
        CloseHandle((HANDLE) hot_map);
    }
    if (hot_file != nullptr) {
        CloseHandle((HANDLE) hot_file);
    }
#endif
    hot_base = nullptr;
    hot_map  = nullptr;
    hot_file = nullptr;
    hot_locked = false;
    hot_index.clear();
}

void llama_moe_stream::open_hot_file() {
    if (hot_path.empty()) {
        return;
    }
#ifdef _WIN32
    if (host_lock == nullptr) {
        LLAMA_LOG_WARN("%s: backend cannot page-lock host memory, hot file disabled\n", __func__);
        return;
    }
    const std::string ipath = hot_path + ".idx";
    FILE * ix = fopen(ipath.c_str(), "r");
    if (ix == nullptr) {
        LLAMA_LOG_WARN("%s: no index at %s, hot file disabled\n", __func__, ipath.c_str());
        return;
    }
    char magic[16] = {};
    int  ver = 0;
    long long n_slabs = 0;
    if (fscanf(ix, "%15s %d %lld", magic, &ver, &n_slabs) != 3 ||
            strcmp(magic, "moe_hot") != 0 || ver != 2) {
        LLAMA_LOG_WARN("%s: %s is not a v2 hot index\n", __func__, ipath.c_str());
        fclose(ix);
        return;
    }
    hot_index.reserve((size_t) n_slabs*2);
    for (long long k = 0; k < n_slabs; k++) {
        long long fi = 0, src = 0, nb = 0, ho = 0;
        if (fscanf(ix, " %lld %lld %lld %lld", &fi, &src, &nb, &ho) != 4) {
            break;
        }
        hot_index[((uint64_t) (uint16_t) fi << 48) | (uint64_t) src] = (size_t) ho;
    }
    fclose(ix);

    // READ-WRITE on purpose: a read-only mapping cannot be page-locked on this platform.
    // Nothing ever writes through it.
    HANDLE fh = CreateFileA(hot_path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        LLAMA_LOG_WARN("%s: cannot open %s read-write (%lu), hot file disabled\n",
                __func__, hot_path.c_str(), GetLastError());
        hot_index.clear();
        return;
    }
    LARGE_INTEGER sz = {};
    GetFileSizeEx(fh, &sz);
    HANDLE mh = CreateFileMappingA(fh, nullptr, PAGE_READWRITE, 0, 0, nullptr);
    if (mh == nullptr) {
        CloseHandle(fh);
        LLAMA_LOG_WARN("%s: CreateFileMapping failed (%lu), hot file disabled\n", __func__, GetLastError());
        hot_index.clear();
        return;
    }
    void * base = MapViewOfFile(mh, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
    if (base == nullptr) {
        CloseHandle(mh);
        CloseHandle(fh);
        LLAMA_LOG_WARN("%s: MapViewOfFile failed (%lu), hot file disabled\n", __func__, GetLastError());
        hot_index.clear();
        return;
    }

    const int64_t t0 = ggml_time_us();
    // page it in before locking, in parallel - the lock itself will not do the I/O for us
    {
        const size_t total = (size_t) sz.QuadPart;
        const int32_t nthr = std::max(1, n_io_threads);
        std::atomic<size_t> next{0};
        const size_t CHUNK = 64ull << 20;
        std::vector<std::thread> ts;
        std::atomic<uint64_t> sink{0};
        for (int32_t t = 0; t < nthr; t++) {
            ts.emplace_back([&]() {
                uint64_t acc = 0;
                for (;;) {
                    const size_t o = next.fetch_add(CHUNK);
                    if (o >= total) {
                        break;
                    }
                    const size_t end = std::min(total, o + CHUNK);
                    for (size_t q = o; q < end; q += 4096) {
                        acc += ((const volatile uint8_t *) base)[q];
                    }
                }
                sink += acc;
            });
        }
        for (auto & th : ts) {
            th.join();
        }
    }
    const double t_touch = (ggml_time_us() - t0)/1e6;

    const int64_t t1 = ggml_time_us();
    if (!host_lock(base, (size_t) sz.QuadPart)) {
        UnmapViewOfFile(base);
        CloseHandle(mh);
        CloseHandle(fh);
        LLAMA_LOG_WARN("%s: could not page-lock %.2f GiB, hot file disabled\n",
                __func__, sz.QuadPart/1073741824.0);
        hot_index.clear();
        return;
    }
    hot_base   = base;
    hot_size   = (size_t) sz.QuadPart;
    hot_file   = fh;
    hot_map    = mh;
    hot_locked = true;
    LLAMA_LOG_INFO("%s: hot expert file %.2f GiB, %zu experts, paged in %.1fs, locked in %.1fs\n",
            __func__, hot_size/1073741824.0, hot_index.size(), t_touch, (ggml_time_us() - t1)/1e6);
#else
    LLAMA_LOG_WARN("%s: hot expert file is Windows-only for now\n", __func__);
#endif
}

void llama_moe_stream::warm_from_heat() {
    FILE * f = fopen(heat_path.c_str(), "r");
    if (f == nullptr) {
        if (debug) {
            fprintf(stderr, "moe stream: no heat file at %s, starting cold\n", heat_path.c_str());
            fflush(stderr);
        }
        return;
    }

    char magic[32] = {};
    int  version   = 0;
    if (fscanf(f, "%31s %d", magic, &version) != 2 || strcmp(magic, "moe_heat") != 0 ||
            (version != 1 && version != 2)) {
        LLAMA_LOG_WARN("%s: %s is not a v1/v2 heat file\n", __func__, heat_path.c_str());
        fclose(f);
        return;
    }

    struct heat_entry { int32_t e; uint32_t h; uint32_t tot; };
    std::vector<std::vector<heat_entry>> ranked(layers.size());
    size_t il = 0, n = 0;
    while (fscanf(f, " L %zu %zu", &il, &n) == 2) {
        if (il >= layers.size()) {
            break;
        }
        ranked[il].reserve(n);
        for (size_t i = 0; i < n; i++) {
            int32_t  e = -1;
            uint32_t h = 0, tot = 0;
            if (fscanf(f, " %d %u", &e, &h) != 2) {
                break;
            }
            if (version >= 2 && fscanf(f, " %u", &tot) != 1) {
                break;
            }
            // seed eviction with something non-zero even where the decayed heat aged
            // out, or the warm set is evicted again within ~30 tokens
            if (h == 0 && tot > 0) {
                h = 1;
            }
            if (e >= 0) {
                ranked[il].push_back({ e, h, tot > 0 ? tot : h });
            }
        }
    }
    fclose(f);

    const int64_t t0 = ggml_time_us();
    size_t n_slots_filled = 0;
    {
        std::unique_lock<std::mutex> lk(mtx);
        start_workers_locked();
        for (size_t i = 0; i < layers.size(); i++) {
            auto & sl = layers[i];
            if (!sl || ranked[i].empty()) {
                continue;
            }
            // eviction ranks by route_hotness first, so a cache warmed without it would be
            // thrown away by the first few misses
            for (const auto & r : ranked[i]) {
                if ((uint32_t) r.e < sl->n_expert) {
                    sl->route_hotness[r.e] = r.h;
                    // also the undecayed count, so the page-cache admission band treats a
                    // warmed expert as known rather than as a first-ever touch
                    sl->route_total[r.e] = r.tot;
                }
            }

            const size_t want = std::min<size_t>(ranked[i].size(), sl->n_slots);
            for (size_t k = want; k-- > 0; ) {
                const int32_t e = ranked[i][k].e;
                if ((uint32_t) e >= sl->n_expert || sl->expert_slot.count(e)) {
                    continue;
                }
                const int32_t slot = (int32_t) k;
                reserve_slot_locked(*sl, e, slot);
                enqueue_weights_locked(*sl, e, slot);
                n_slots_filled++;
            }
        }
        // the graph has not run yet, so nothing can be evicted out from under us
        cv_done.wait(lk, [&]{
            if (load_failed) {
                return true;
            }
            for (const auto & sl : layers) {
                if (!sl) {
                    continue;
                }
                for (uint32_t s = 0; s < sl->n_slots; s++) {
                    if (sl->slot_state[s] == LLAMA_MOE_STREAM_SLOT_LOADING) {
                        return false;
                    }
                }
            }
            return true;
        });
    }

    // Beyond the device cache, read further down each ranking with ordinary buffered reads so
    // the slabs end up on the standby list. This is what the demand misses would otherwise
    // spend hundreds of tokens doing.
    // Warming is itself an I/O job, so it uses the same per-worker handles as the loader:
    // on one shared handle this loop ran at ~1 GB/s and a 16 GiB warm was unaffordable.
    std::atomic<size_t> warmed_a{0};
    const size_t budget = (size_t) (warm_extra_gb * 1024.0*1024.0*1024.0);
    if (budget > 0) {
        struct warm_item { uint16_t file_idx; size_t offs; size_t len; };
        std::vector<warm_item> items;
        size_t planned = 0;
        for (size_t k = 0; planned < budget; k++) {
            bool any = false;
            for (size_t i2 = 0; i2 < layers.size() && planned < budget; i2++) {
                auto & sl = layers[i2];
                if (!sl) {
                    continue;
                }
                const size_t idx = sl->n_slots + k;
                if (idx >= ranked[i2].size()) {
                    continue;
                }
                any = true;
                const int32_t e = ranked[i2][idx].e;
                for (const auto & wt : sl->weights) {
                    items.push_back({ wt.file_idx, wt.offs + (size_t) e*wt.nb_expert, wt.nb_expert });
                    planned += wt.nb_expert;
                }
            }
            if (!any) {
                break;
            }
        }

        // Warm coldest-first. The page cache holds less than the full ranking, so reading
        // hottest-first means the hottest slabs are the ones the rest of the warm evicts -
        // the warm would end up holding exactly the wrong half of what it read.
        std::reverse(items.begin(), items.end());

        const int32_t nthr = std::max(1, n_io_threads);
        std::atomic<size_t> next{0};
        std::vector<std::thread> ts;
        for (int32_t t = 0; t < nthr; t++) {
            ts.emplace_back([&, t]() {
                uint8_t * buf = (uint8_t *) moe_aligned_alloc(max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN);
                if (buf == nullptr) {
                    return;
                }
                for (;;) {
                    const size_t k = next.fetch_add(1);
                    if (k >= items.size()) {
                        break;
                    }
                    const auto & it = items[k];
                    bool ok = false;
#ifdef _WIN32
                    if (!h_rand.empty()) {
                        ok = llama_moe_stream_win_pread(h_rand[t % (int32_t) h_rand.size()][it.file_idx],
                                                        buf, it.len, it.offs);
                    } else
#endif
                    {
                        ok = llama_moe_stream_pread(*files[it.file_idx], buf, it.len, it.offs, false) != nullptr;
                    }
                    if (ok) {
                        warmed_a.fetch_add(it.len, std::memory_order_relaxed);
                    }
                }
                moe_aligned_free(buf);
            });
        }
        for (auto & th : ts) {
            th.join();
        }
    }
    const size_t warmed = warmed_a.load();

    if (debug) {
        fprintf(stderr, "moe stream: warmed %zu device slots + %.2f GiB into the page cache in %.1f s\n",
                n_slots_filled, (double) warmed/(1024.0*1024.0*1024.0),
                (ggml_time_us() - t0)/1e6);
        fflush(stderr);
    }
}

bool llama_moe_stream::init_staging_pool() {
    if (h2d_async == nullptr || h2d_sync == nullptr) {
        return false;
    }
    auto * host_buft = pinned_buft();
    if (host_buft == nullptr) {
        return false;
    }
    // Enough slabs that every worker can hold one while the uploader still has a queue to
    // drain; too few and the workers block on the pool instead of reading ahead.
    n_staging      = std::max(16, 3*std::max(1, n_io_threads));
    staging_stride = (max_nb_expert + 2*MOE_STREAM_DIRECT_ALIGN + 4095) & ~(size_t) 4095;
    staging_buf    = ggml_backend_buft_alloc_buffer(host_buft, staging_stride*(size_t) n_staging);
    if (staging_buf == nullptr) {
        n_staging = 0;
        return false;
    }
    staging_base = (uint8_t *) ggml_backend_buffer_get_base(staging_buf);
    if (((uintptr_t) staging_base) % MOE_STREAM_DIRECT_ALIGN != 0) {
        ggml_backend_buffer_free(staging_buf);
        staging_buf  = nullptr;
        staging_base = nullptr;
        n_staging    = 0;
        return false;
    }
    staging_free.resize(n_staging);
    for (int32_t i = 0; i < n_staging; i++) {
        staging_free[i] = i;
    }
    return true;
}

void llama_moe_stream::enqueue_weights_locked(llama_moe_stream_layer & sl, int32_t expert, int32_t slot) {
    const int32_t n = split_weights ? (int32_t) sl.weights.size() : 1;
    for (int32_t i = 0; i < n; i++) {
        // the admission band keys on the UNDECAYED count: a warmed expert whose decayed
        // hotness has aged out is still in the page cache, and reading it unbuffered would
        // go to disk for bytes that are already in RAM
        q_demand.push_back({ &sl, expert, slot, split_weights ? i : -1, sl.slot_gen[slot], sl.route_total[expert] });
        cv_work.notify_one();
    }
}

void llama_moe_stream::uploader_loop() {
    std::vector<llama_moe_stream_upload> batch;
    std::unique_lock<std::mutex> lk(mtx);
    while (true) {
        cv_upload.wait(lk, [&]{ return shutting_down || !q_upload.empty(); });
        if (shutting_down && q_upload.empty()) {
            break;
        }
        batch.clear();
        batch.reserve(q_upload.size());
        while (!q_upload.empty()) {
            batch.push_back(q_upload.front());
            q_upload.pop_front();
        }
        lk.unlock();

        const int64_t t0 = ggml_time_us();
        for (const auto & u : batch) {
            const auto & wt = u.sl->weights[u.widx];
            const void * src = u.src != nullptr ? (const void *) u.src
                                                : (const void *) (staging_base + (size_t) u.buf*staging_stride);
            h2d_async(wt.cache, src, (size_t) u.slot*wt.nb_expert, wt.nb_expert);
        }
        h2d_sync();
        const int64_t dt = ggml_time_us() - t0;

        lk.lock();
        stats.t_upload_us += dt;
        for (const auto & u : batch) {
            auto & sl = *u.sl;
            const uint32_t bit = 1u << u.widx;
            if (u.buf >= 0) {
                staging_free.push_back(u.buf);
            }
            sl.slot_claimed[u.slot] &= ~bit;
            // a reservation can have been superseded while the copy was in flight; the slab
            // still landed in the right slot, but the slot no longer holds that expert
            if (u.gen != sl.slot_gen[u.slot]) {
                continue;
            }
            sl.slot_done[u.slot] |= bit;
            if (sl.slot_done[u.slot] == sl.weights_mask()) {
                sl.slot_state[u.slot] = LLAMA_MOE_STREAM_SLOT_RESIDENT;
            }
        }
        cv_done.notify_all();
        cv_upload.notify_all(); // workers may be waiting on a staging slab
    }
}


// ---- page-locked hot-expert file -------------------------------------------------------

const uint8_t * llama_moe_stream::hot_lookup(uint16_t file_idx, size_t src_offs, size_t nb) const {
    if (hot_base == nullptr) {
        return nullptr;
    }
    const auto it = hot_index.find(((uint64_t) file_idx << 48) | (uint64_t) src_offs);
    if (it == hot_index.end() || it->second + nb > hot_size) {
        return nullptr;
    }
    return (const uint8_t *) hot_base + it->second;
}
