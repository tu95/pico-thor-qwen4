#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <unordered_set>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pico {
namespace {

// ============================================================================
// Minimal, fast, zero-dependency JSON parser for safetensors headers & index
// ============================================================================
struct JsonScanner {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }
    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }
    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                char c = *p++;
                switch (c) {
                    case '"': case '\\': case '/': out.push_back(c); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (p + 4 > end) return false;
                        p += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(c); break;
                }
            } else {
                const char* s = p;
                while (p < end && *p != '"' && *p != '\\') ++p;
                out.append(s, (size_t)(p - s));
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }
    bool parse_int64(int64_t& out) {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (uint64_t)(*p - '0');
            ++p;
        }
        out = neg ? -(int64_t)v : (int64_t)v;
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') {
            std::string tmp;
            return parse_string(tmp);
        }
        if (c == '{') {
            ++p;
            if (consume('}')) return true;
            while (true) {
                std::string k;
                if (!parse_string(k)) return false;
                if (!consume(':')) return false;
                if (!skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (c == '[') {
            ++p;
            if (consume(']')) return true;
            while (true) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
        return true;
    }
};

DType parse_dtype(const std::string& s) {
    if (s == "F32")     return DType::F32;
    if (s == "BF16")    return DType::BF16;
    if (s == "F16")     return DType::F16;
    if (s == "F8_E4M3") return DType::F8_E4M3;
    if (s == "U8")      return DType::U8;
    if (s == "I64")     return DType::I64;
    if (s == "I32")     return DType::I32;
    return DType::Unknown;
}

bool pread_exact(int fd, void* buf, size_t n, uint64_t off) {
    uint8_t* dst = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::pread(fd, dst + got, n - got, (off_t)(off + got));
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

bool file_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

float fp8_e4m3_host(uint8_t b) {
    uint32_t sign = (b >> 7) & 1u;
    uint32_t exp  = (b >> 3) & 0xFu;
    uint32_t man  = b & 0x7u;
    if (exp == 15u && man == 7u) return 0.0f; // NaN -> 0
    float v;
    if (exp == 0u) {
        v = std::ldexp((float)man / 8.0f, -6);
    } else {
        v = std::ldexp(1.0f + (float)man / 8.0f, (int)exp - 7);
    }
    return sign ? -v : v;
}

uint16_t f32_to_bf16_host(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    // round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

float bf16_to_f32_host(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float fp16_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man  = h & 0x3FFu;
    uint32_t u;
    if (exp == 0) {
        if (man == 0) u = sign;
        else {
            float f = std::ldexp((float)man / 1024.0f, -14);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (man << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

} // namespace

// ============================================================================
// SafetensorsRepo
// ============================================================================
bool SafetensorsRepo::parse_shard_header(int file_idx, const std::string& full_path, std::string& err) {
    int fd = ::open(full_path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "cannot open safetensors shard: " + full_path;
        return false;
    }
    uint64_t hdr_len = 0;
    if (!pread_exact(fd, &hdr_len, 8, 0) || hdr_len == 0 || hdr_len > (128ull << 20)) {
        ::close(fd);
        err = "invalid safetensors header length in " + full_path;
        return false;
    }
    std::string hdr(hdr_len, '\0');
    if (!pread_exact(fd, hdr.data(), hdr_len, 8)) {
        ::close(fd);
        err = "truncated safetensors header in " + full_path;
        return false;
    }
    ::close(fd);

    const uint64_t data_base = 8 + hdr_len;
    JsonScanner sc{hdr.data(), hdr.data() + hdr.size()};
    if (!sc.consume('{')) { err = "malformed header JSON in " + full_path; return false; }
    if (sc.consume('}')) return true;

    while (true) {
        std::string key;
        if (!sc.parse_string(key) || !sc.consume(':')) {
            err = "malformed key in header of " + full_path;
            return false;
        }
        if (key == "__metadata__") {
            if (!sc.skip_value()) { err = "bad __metadata__ in " + full_path; return false; }
        } else {
            if (!sc.consume('{')) { err = "expected object for " + key; return false; }
            TensorEntry e;
            e.name = key;
            e.file_idx = file_idx;
            uint64_t off0 = 0, off1 = 0;
            bool got_off = false;
            if (!sc.consume('}')) {
                while (true) {
                    std::string fk;
                    if (!sc.parse_string(fk) || !sc.consume(':')) {
                        err = "bad field in " + key;
                        return false;
                    }
                    if (fk == "dtype") {
                        std::string ds;
                        if (!sc.parse_string(ds)) { err = "bad dtype in " + key; return false; }
                        e.dtype = parse_dtype(ds);
                    } else if (fk == "shape") {
                        if (!sc.consume('[')) { err = "bad shape in " + key; return false; }
                        if (!sc.consume(']')) {
                            while (true) {
                                int64_t d = 0;
                                if (!sc.parse_int64(d)) { err = "bad shape dim in " + key; return false; }
                                e.shape.push_back(d);
                                if (sc.consume(']')) break;
                                if (!sc.consume(',')) { err = "bad shape sep in " + key; return false; }
                            }
                        }
                    } else if (fk == "data_offsets") {
                        int64_t a = 0, b = 0;
                        if (!sc.consume('[') || !sc.parse_int64(a) || !sc.consume(',') ||
                            !sc.parse_int64(b) || !sc.consume(']')) {
                            err = "bad data_offsets in " + key;
                            return false;
                        }
                        off0 = (uint64_t)a;
                        off1 = (uint64_t)b;
                        got_off = true;
                    } else {
                        if (!sc.skip_value()) { err = "bad field val in " + key; return false; }
                    }
                    if (sc.consume('}')) break;
                    if (!sc.consume(',')) { err = "bad obj sep in " + key; return false; }
                }
            }
            if (!got_off || off1 < off0) {
                err = "missing/invalid data_offsets for " + key;
                return false;
            }
            e.file_offset = data_base + off0;
            e.nbytes = off1 - off0;
            tensors_.emplace(e.name, std::move(e));
        }
        if (sc.consume('}')) break;
        if (!sc.consume(',')) { err = "bad top-level sep in " + full_path; return false; }
    }
    return true;
}

bool SafetensorsRepo::open(const std::string& path, std::string& err) {
    files_.clear();
    tensors_.clear();

    if (file_exists(path)) {
        files_.push_back(path);
        return parse_shard_header(0, path, err);
    }
    if (!dir_exists(path)) {
        err = "path does not exist: " + path;
        return false;
    }

    const std::string single = path + "/model.safetensors";
    const std::string adapter = path + "/adapter_model.safetensors";
    const std::string idx_path = path + "/model.safetensors.index.json";

    if (file_exists(idx_path)) {
        int fd = ::open(idx_path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open " + idx_path; return false; }
        struct stat st;
        ::fstat(fd, &st);
        std::string raw((size_t)st.st_size, '\0');
        if (!pread_exact(fd, raw.data(), raw.size(), 0)) {
            ::close(fd);
            err = "failed reading " + idx_path;
            return false;
        }
        ::close(fd);

        // Extract unique shard filenames from weight_map
        std::unordered_set<std::string> shard_set;
        JsonScanner sc{raw.data(), raw.data() + raw.size()};
        if (!sc.consume('{')) { err = "malformed index json"; return false; }
        if (!sc.consume('}')) {
            while (true) {
                std::string k;
                if (!sc.parse_string(k) || !sc.consume(':')) { err = "bad index key"; return false; }
                if (k == "weight_map") {
                    if (!sc.consume('{')) { err = "bad weight_map"; return false; }
                    if (!sc.consume('}')) {
                        while (true) {
                            std::string tk, fn;
                            if (!sc.parse_string(tk) || !sc.consume(':') || !sc.parse_string(fn)) {
                                err = "bad weight_map entry";
                                return false;
                            }
                            shard_set.insert(fn);
                            if (sc.consume('}')) break;
                            if (!sc.consume(',')) { err = "bad weight_map sep"; return false; }
                        }
                    }
                } else {
                    if (!sc.skip_value()) { err = "bad index metadata"; return false; }
                }
                if (sc.consume('}')) break;
                if (!sc.consume(',')) { err = "bad index sep"; return false; }
            }
        }
        std::vector<std::string> sorted(shard_set.begin(), shard_set.end());
        std::sort(sorted.begin(), sorted.end());
        for (const auto& fn : sorted) {
            std::string full = path + "/" + fn;
            int idx = (int)files_.size();
            files_.push_back(full);
            if (!parse_shard_header(idx, full, err)) return false;
        }
        return true;
    }

    if (file_exists(single)) {
        files_.push_back(single);
        return parse_shard_header(0, single, err);
    }

    if (file_exists(adapter)) {
        files_.push_back(adapter);
        return parse_shard_header(0, adapter, err);
    }

    err = "no model.safetensors, adapter_model.safetensors, or model.safetensors.index.json in " + path;
    return false;
}

const TensorEntry* SafetensorsRepo::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

const TensorEntry& SafetensorsRepo::require(const std::string& name) const {
    const TensorEntry* t = find(name);
    if (!t) throw std::runtime_error("missing required safetensors tensor: " + name);
    return *t;
}

bool SafetensorsRepo::read_tensor_raw(const TensorEntry& t, void* dst, std::string& err) const {
    int fd = ::open(files_[t.file_idx].c_str(), O_RDONLY);
    if (fd < 0) { err = "open failed: " + files_[t.file_idx]; return false; }
    bool ok = pread_exact(fd, dst, t.nbytes, t.file_offset);
    ::close(fd);
    if (!ok) err = "pread failed for " + t.name;
    return ok;
}

bool SafetensorsRepo::read_tensor_f32(const TensorEntry& t, std::vector<float>& out, std::string& err) const {
    int64_t n = t.numel();
    out.resize((size_t)n);
    if (t.dtype == DType::F32) {
        return read_tensor_raw(t, out.data(), err);
    } else if (t.dtype == DType::BF16) {
        std::vector<uint16_t> tmp((size_t)n);
        if (!read_tensor_raw(t, tmp.data(), err)) return false;
        for (int64_t i = 0; i < n; ++i) out[i] = bf16_to_f32_host(tmp[i]);
        return true;
    } else if (t.dtype == DType::F16) {
        std::vector<uint16_t> tmp((size_t)n);
        if (!read_tensor_raw(t, tmp.data(), err)) return false;
        for (int64_t i = 0; i < n; ++i) out[i] = fp16_to_f32_host(tmp[i]);
        return true;
    }
    err = "unsupported dtype for read_tensor_f32: " + t.name;
    return false;
}

bool SafetensorsRepo::read_tensor_i64(const TensorEntry& t, std::vector<int64_t>& out, std::string& err) const {
    if (t.dtype != DType::I64) { err = "expected I64 for " + t.name; return false; }
    out.resize((size_t)t.numel());
    return read_tensor_raw(t, out.data(), err);
}

// ============================================================================
// PleDiskReader: Zero-VRAM, Zero-Page-Cache Direct Safetensors PLE N-gram Lookup
// ============================================================================
struct PleDiskReader::IoPool {
    static constexpr int kPoolWorkers = 11; // + caller thread = 12 parallel O_DIRECT I/O workers
    std::mutex              dispatch_mu;
    std::mutex              mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::vector<std::thread> threads;
    const std::function<void()>* cur_fn = nullptr;
    uint64_t gen = 0;
    int      active_workers = 0;
    int      done_workers   = 0;
    bool     stop = false;

    IoPool() {
        threads.reserve(kPoolWorkers);
        for (int i = 0; i < kPoolWorkers; ++i) {
            threads.emplace_back([this, i]() {
                uint64_t seen_gen = 0;
                for (;;) {
                    const std::function<void()>* fn = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || (gen != seen_gen && i < active_workers); });
                        if (stop) return;
                        seen_gen = gen;
                        fn = cur_fn;
                    }
                    if (fn) (*fn)();
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (++done_workers == active_workers) {
                            cv_done.notify_one();
                        }
                    }
                }
            });
        }
    }

    ~IoPool() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv_work.notify_all();
        for (auto& t : threads) {
            if (t.joinable()) t.join();
        }
    }

    bool try_run(int n_threads, const std::function<void()>& fn) {
        std::unique_lock<std::mutex> dlk(dispatch_mu, std::try_to_lock);
        if (!dlk.owns_lock()) return false;
        const int nw = std::min(kPoolWorkers, std::max(0, n_threads - 1));
        if (nw <= 0) {
            fn();
            return true;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn = &fn;
            active_workers = nw;
            done_workers = 0;
            ++gen;
        }
        cv_work.notify_all();
        fn();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return done_workers == active_workers; });
            cur_fn = nullptr;
        }
        return true;
    }
};

PleDiskReader::~PleDiskReader() {
    delete io_pool_;
    io_pool_ = nullptr;
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
}

void PleDiskReader::run_io_parallel(int n_tasks, int max_threads, const std::function<void()>& worker_fn) const {
    const int n_threads = std::min(max_threads, n_tasks);
    if (n_threads <= 1) {
        worker_fn();
        return;
    }
    if (io_pool_ && io_pool_->try_run(n_threads, worker_fn)) {
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)(n_threads - 1));
    for (int th = 1; th < n_threads; ++th) workers.emplace_back(worker_fn);
    worker_fn();
    for (auto& w : workers) w.join();
}

bool PleDiskReader::init(const SafetensorsRepo& repo, std::string& err) {
    const std::string pfx = "model.language_model.layers.1.ple.ple_embedding.";

    std::vector<int64_t> mult, vsz, voff;
    std::vector<float> wscale;
    if (!repo.read_tensor_i64(repo.require(pfx + "layer_multipliers"), mult, err)) return false;
    if (!repo.read_tensor_i64(repo.require(pfx + "ngram_heads_vocab_sizes"), vsz, err)) return false;
    if (!repo.read_tensor_i64(repo.require(pfx + "ngram_heads_offsets"), voff, err)) return false;
    if (!repo.read_tensor_f32(repo.require(pfx + "ngram_embedding.weight_scale"), wscale, err)) return false;

    if (mult.size() != 3 || vsz.size() != 16 || voff.size() != 16 || wscale.empty()) {
        err = "unexpected PLE metadata shapes";
        return false;
    }
    for (int i = 0; i < 3; ++i) multipliers_[i] = mult[i];
    for (int i = 0; i < 16; ++i) {
        head_vocab_sizes_[i] = vsz[i];
        head_offsets_[i] = voff[i];
    }
    weight_scale_ = wscale[0];

    // Precompute exact FP8-E4M3 * weight_scale -> BF16 LUT (256 entries, instant dequant!)
    for (int b = 0; b < 256; ++b) {
        float v = fp8_e4m3_host((uint8_t)b) * weight_scale_;
        fp8_to_bf16_lut_[b] = f32_to_bf16_host(v);
    }

    // Open unique shard files holding ngram_embedding.shard_0..127 with O_DIRECT (Linux) / F_NOCACHE (macOS)
    std::unordered_map<int, int> repo_to_local_fd;
    for (int s = 0; s < 128; ++s) {
        const TensorEntry& t = repo.require(pfx + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
        if (s == 0) shard_rows_ = t.shape[0];
        if (t.dtype != DType::F8_E4M3 || t.shape.size() != 2 || t.shape[0] != shard_rows_ || t.shape[1] != 128) {
            err = "unexpected PLE shard shape/dtype for shard_" + std::to_string(s);
            return false;
        }
        auto it = repo_to_local_fd.find(t.file_idx);
        int local_idx;
        if (it == repo_to_local_fd.end()) {
            const std::string& fpath = repo.files()[t.file_idx];
            int fd = -1;
            bool is_direct = false;
#ifdef O_DIRECT
            fd = ::open(fpath.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                is_direct = true;
            } else {
                fd = ::open(fpath.c_str(), O_RDONLY);
            }
#else
            fd = ::open(fpath.c_str(), O_RDONLY);
#ifdef F_NOCACHE
            if (fd >= 0) ::fcntl(fd, F_NOCACHE, 1);
#endif
#endif
            if (fd < 0) {
                err = "failed to open PLE shard file: " + fpath;
                return false;
            }
            local_idx = (int)fds_.size();
            fds_.push_back(fd);
            fd_direct_.push_back(is_direct);
            repo_to_local_fd[t.file_idx] = local_idx;
        } else {
            local_idx = it->second;
        }
        shards_[s] = {local_idx, t.file_offset};
    }
    // Configurable 2-way set-associative PLE userspace cache (default 2048 MiB, env PICO_PLE_CACHE_MB=0..8192)
    size_t cache_mb = 2048;
    if (const char* env_mb = std::getenv("PICO_PLE_CACHE_MB")) {
        long v = std::strtol(env_mb, nullptr, 10);
        if (v <= 0) cache_mb = 0;
        else if (v > 8192) cache_mb = 8192;
        else cache_mb = (size_t)v;
    }
    cache_sets_ = 0;
    cache_tags_.clear();
    cache_lru_.clear();
    cache_data_.clear();
    if (cache_mb > 0) {
        const size_t raw_sets = (cache_mb * (1024ull * 1024ull / 128ull)) / kCacheWays;
        size_t pow2_sets = 1024;
        while ((pow2_sets << 1) <= raw_sets) pow2_sets <<= 1;
        cache_sets_ = pow2_sets;
        cache_tags_.assign(cache_sets_ * kCacheWays, -1);
        cache_lru_.assign(cache_sets_, 0);
        cache_data_.resize(cache_sets_ * kCacheWays * 128ull);
        fprintf(stderr, "[pico-qwen4] PLE 2-way cache: %zu MiB (%zu sets x %zu ways, 4 KiB page backfill)\n",
                (cache_data_.size()) >> 20, cache_sets_, kCacheWays);
    }
    for (size_t i = 0; i < kCacheStripes; ++i) cache_locks_[i].clear();
    if (!io_pool_) io_pool_ = new IoPool();
    return true;
}

bool PleDiskReader::cache_has(int64_t global_row) const {
    if (cache_sets_ == 0) return false;
    uint64_t hk = (uint64_t)global_row + 0x9E3779B97F4A7C15ull;
    hk = (hk ^ (hk >> 30)) * 0xBF58476D1CE4E5B9ull;
    hk = (hk ^ (hk >> 27)) * 0x94D049BB133111EBull;
    hk ^= (hk >> 31);
    const size_t set_idx = (size_t)(hk & (cache_sets_ - 1));
    const size_t stripe  = set_idx & (kCacheStripes - 1);
    const size_t base    = set_idx * kCacheWays;

    while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
    const bool hit = (cache_tags_[base] == global_row || cache_tags_[base + 1] == global_row);
    cache_locks_[stripe].clear(std::memory_order_release);
    return hit;
}

bool PleDiskReader::cache_probe(int64_t global_row, uint8_t out_fp8[128]) const {
    if (cache_sets_ == 0) return false;
    uint64_t hk = (uint64_t)global_row + 0x9E3779B97F4A7C15ull;
    hk = (hk ^ (hk >> 30)) * 0xBF58476D1CE4E5B9ull;
    hk = (hk ^ (hk >> 27)) * 0x94D049BB133111EBull;
    hk ^= (hk >> 31);
    const size_t set_idx = (size_t)(hk & (cache_sets_ - 1));
    const size_t stripe  = set_idx & (kCacheStripes - 1);
    const size_t base    = set_idx * kCacheWays;

    bool hit = false;
    while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
    if (cache_tags_[base] == global_row) {
        std::memcpy(out_fp8, cache_data_.data() + base * 128ull, 128);
        cache_lru_[set_idx] = 0;
        hit = true;
    } else if (cache_tags_[base + 1] == global_row) {
        std::memcpy(out_fp8, cache_data_.data() + (base + 1) * 128ull, 128);
        cache_lru_[set_idx] = 1;
        hit = true;
    }
    cache_locks_[stripe].clear(std::memory_order_release);
    return hit;
}

void PleDiskReader::cache_insert(int64_t global_row, const uint8_t fp8[128], bool is_demand) const {
    if (cache_sets_ == 0) return;
    uint64_t hk = (uint64_t)global_row + 0x9E3779B97F4A7C15ull;
    hk = (hk ^ (hk >> 30)) * 0xBF58476D1CE4E5B9ull;
    hk = (hk ^ (hk >> 27)) * 0x94D049BB133111EBull;
    hk ^= (hk >> 31);
    const size_t set_idx = (size_t)(hk & (cache_sets_ - 1));
    const size_t stripe  = set_idx & (kCacheStripes - 1);
    const size_t base    = set_idx * kCacheWays;

    while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
    if (cache_tags_[base] == global_row) {
        if (is_demand) cache_lru_[set_idx] = 0;
    } else if (cache_tags_[base + 1] == global_row) {
        if (is_demand) cache_lru_[set_idx] = 1;
    } else if (cache_tags_[base] < 0) {
        cache_tags_[base] = global_row;
        std::memcpy(cache_data_.data() + base * 128ull, fp8, 128);
        cache_lru_[set_idx] = is_demand ? 0 : 1;
    } else if (cache_tags_[base + 1] < 0) {
        cache_tags_[base + 1] = global_row;
        std::memcpy(cache_data_.data() + (base + 1) * 128ull, fp8, 128);
        cache_lru_[set_idx] = is_demand ? 1 : 0;
    } else if (is_demand) {
        // Only demand rows evict occupied ways; speculative page-neighbor backfills never pollute hot sets!
        const size_t victim = 1u - (size_t)(cache_lru_[set_idx] & 1u);
        cache_tags_[base + victim] = global_row;
        std::memcpy(cache_data_.data() + (base + victim) * 128ull, fp8, 128);
        cache_lru_[set_idx] = (uint8_t)victim;
    }
    cache_locks_[stripe].clear(std::memory_order_release);
}

void PleDiskReader::backfill_page_to_cache(int64_t shard_id, uint64_t aligned_off, size_t valid_len,
                                           const uint8_t* bounce, int64_t demand_row) const {
    if (cache_sets_ == 0 || valid_len < 128ull) return;
    const ShardLoc& loc = shards_[shard_id];
    const uint64_t shard_beg = loc.file_offset;
    const uint64_t shard_end = shard_beg + (uint64_t)shard_rows_ * 128ull;
    const uint64_t buf_beg   = aligned_off;
    const uint64_t buf_end   = aligned_off + (uint64_t)valid_len;
    const uint64_t ov_beg    = std::max(buf_beg, shard_beg);
    const uint64_t ov_end    = std::min(buf_end, shard_end);
    if (ov_beg + 128ull > ov_end) return;

    const int64_t r_first  = (int64_t)(((ov_beg - shard_beg) + 127ull) / 128ull);
    const int64_t r_end    = std::min<int64_t>(shard_rows_, (int64_t)((ov_end - shard_beg) / 128ull));
    const int64_t row_base = shard_id * shard_rows_;
    for (int64_t r = r_first; r < r_end; ++r) {
        const int64_t gr = row_base + r;
        const uint64_t off_in_buf = (shard_beg + (uint64_t)r * 128ull) - aligned_off;
        cache_insert(gr, bounce + off_in_buf, gr == demand_row);
    }
}

void PleDiskReader::compute_ngram_rows(const int32_t prev_tokens[2],
                                       const int32_t* input_ids,
                                       int T,
                                       int64_t* out_rows_16) const {
    const int64_t m0 = multipliers_[0];
    const int64_t m1 = multipliers_[1];
    const int64_t m2 = multipliers_[2];
    const int32_t eos = eos_token_id_;

    auto tok_at = [&](int idx) -> int32_t {
        if (idx < 0) {
            // idx == -2 -> prev_tokens[0], idx == -1 -> prev_tokens[1]
            int p = idx + 2;
            return (p >= 0 && p < 2) ? prev_tokens[p] : eos;
        }
        return input_ids[idx];
    };

    // Exact match to Qwen4MoeTextNGramEmbedding::_shift_right_ignore_eos:
    //   t0 = tok[pos]
    //   t1 = (tok[pos-1] != eos) ? tok[pos-1] : eos
    //   t2 = (tok[pos-1] != eos && tok[pos-2] != eos) ? tok[pos-2] : eos
    for (int t = 0; t < T; ++t) {
        int32_t raw0 = tok_at(t);
        int32_t raw1 = tok_at(t - 1);
        int32_t raw2 = tok_at(t - 2);

        int64_t t0 = (int64_t)raw0;
        int64_t t1 = (raw1 != eos) ? (int64_t)raw1 : (int64_t)eos;
        int64_t t2 = (raw1 != eos && raw2 != eos) ? (int64_t)raw2 : (int64_t)eos;

        uint64_t mix2 = (uint64_t)(t0 * m0) ^ (uint64_t)(t1 * m1);
        uint64_t mix3 = mix2 ^ (uint64_t)(t2 * m2);

        int64_t* dst = out_rows_16 + (size_t)t * 16;
        for (int h = 0; h < 8; ++h) {
            dst[h] = (int64_t)(mix2 % (uint64_t)head_vocab_sizes_[h]) + head_offsets_[h];
        }
        for (int h = 8; h < 16; ++h) {
            dst[h] = (int64_t)(mix3 % (uint64_t)head_vocab_sizes_[h]) + head_offsets_[h];
        }
    }
}

void PleDiskReader::compute_ngram_rows_tree(const int32_t prev_tokens[2],
                                            const int32_t* tree_tokens,
                                            const int8_t* tree_parents,
                                            int tree_N,
                                            int64_t* out_rows_16) const {
    const int64_t m0 = multipliers_[0];
    const int64_t m1 = multipliers_[1];
    const int64_t m2 = multipliers_[2];
    const int32_t eos = eos_token_id_;

    for (int t = 0; t < tree_N; ++t) {
        const int p1 = (int)tree_parents[t];
        const int p2 = (p1 >= 0) ? (int)tree_parents[p1] : -1;
        const int32_t raw0 = tree_tokens[t];
        const int32_t raw1 = (p1 >= 0) ? tree_tokens[p1] : prev_tokens[1];
        const int32_t raw2 = (p2 >= 0) ? tree_tokens[p2] : ((p1 >= 0) ? prev_tokens[1] : prev_tokens[0]);

        int64_t t0 = (int64_t)raw0;
        int64_t t1 = (raw1 != eos) ? (int64_t)raw1 : (int64_t)eos;
        int64_t t2 = (raw1 != eos && raw2 != eos) ? (int64_t)raw2 : (int64_t)eos;

        uint64_t mix2 = (uint64_t)(t0 * m0) ^ (uint64_t)(t1 * m1);
        uint64_t mix3 = mix2 ^ (uint64_t)(t2 * m2);

        int64_t* dst = out_rows_16 + (size_t)t * 16;
        for (int h = 0; h < 8; ++h) {
            dst[h] = (int64_t)(mix2 % (uint64_t)head_vocab_sizes_[h]) + head_offsets_[h];
        }
        for (int h = 8; h < 16; ++h) {
            dst[h] = (int64_t)(mix3 % (uint64_t)head_vocab_sizes_[h]) + head_offsets_[h];
        }
    }
}

void PleDiskReader::lookup_bf16(const int32_t prev_tokens[2],
                                const int32_t* input_ids,
                                int T,
                                uint16_t* out_bf16) const {
    if (T <= 0) return;
    const int total_reads = T * 16;
    std::vector<int64_t> rows((size_t)total_reads);
    compute_ngram_rows(prev_tokens, input_ids, T, rows.data());
    const bool use_cache = (cache_sets_ > 0);

    // Fast small-T path (decode/verify T <= 16): single-thread cache-hit fast path first (zero OpenMP overhead,
    // zero thread contention with concurrent background prefill PLE prefetch!), then parallel pread for misses only.
    if (T <= 16) {
        int miss_jobs[256];
        int n_miss = 0;
        if (use_cache) {
            uint8_t local_fp8[128];
            for (int job = 0; job < total_reads; ++job) {
                if (cache_probe(rows[job], local_fp8)) {
                    uint16_t* dst = out_bf16 + (size_t)job * 128;
                    for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
                } else {
                    miss_jobs[n_miss++] = job;
                }
            }
            if (n_miss == 0) return;
        } else {
            for (int job = 0; job < total_reads; ++job) miss_jobs[n_miss++] = job;
        }

        std::atomic<int> next_m{0};
        auto wfn = [&]() {
            alignas(4096) uint8_t bounce[8192];
            for (;;) {
                const int mi = next_m.fetch_add(1, std::memory_order_relaxed);
                if (mi >= n_miss) break;
                const int job = miss_jobs[mi];
                const int64_t global_row = rows[job];
                const int64_t shard_id   = global_row / shard_rows_;
                const int64_t local_row  = global_row % shard_rows_;
                const ShardLoc& loc      = shards_[shard_id];
                const uint64_t byte_off  = loc.file_offset + (uint64_t)local_row * 128ull;
                const int fd             = fds_[loc.fd_idx];
                const uint64_t aligned_off = byte_off & ~4095ull;
                const uint64_t in_off      = byte_off - aligned_off;
                const size_t read_len      = ((in_off + 128ull) > 4096ull) ? 8192ull : 4096ull;
                ssize_t r = ::pread(fd, bounce, read_len, (off_t)aligned_off);
                const uint8_t* src_fp8 = nullptr;
                if (r < (ssize_t)(in_off + 128ull)) {
                    std::memset(bounce, 0, 128);
                    src_fp8 = bounce;
                } else {
                    src_fp8 = bounce + in_off;
                    if (use_cache) cache_insert(global_row, src_fp8, /*is_demand=*/true);
                }
                uint16_t* dst = out_bf16 + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[src_fp8[d]];
            }
        };
        run_io_parallel(n_miss, 12, wfn);
        return;
    }

    // Prefill path (T > 16):
    //   1) Parallel 2-way cache probe (fills hits immediately)
    //   2) Deduplicate & sort misses by global_row
    //   3) Coalesce misses falling on the SAME 4 KiB/8 KiB aligned NVMe page into 1 pread!
    //   4) 64-thread pread + scatter-dequant + non-polluting 32-row page backfill!
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        #pragma omp parallel for num_threads(4) schedule(static)
        for (int job = 0; job < total_reads; ++job) {
            uint8_t local_fp8[128];
            if (cache_probe(rows[job], local_fp8)) {
                is_miss[job] = 0;
                uint16_t* dst = out_bf16 + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
            }
        }
    }

    struct MissItem { int64_t row; int32_t job; };
    std::vector<MissItem> misses;
    misses.reserve((size_t)total_reads);
    for (int job = 0; job < total_reads; ++job) {
        if (is_miss[job]) misses.push_back({rows[job], job});
    }
    if (misses.empty()) return;

    std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
        return a.row < b.row;
    });

    struct UniqueSpan { int64_t row; int32_t beg; int32_t end; };
    std::vector<UniqueSpan> spans;
    spans.reserve(misses.size());
    for (int32_t i = 0; i < (int32_t)misses.size(); ) {
        int32_t j = i + 1;
        while (j < (int32_t)misses.size() && misses[j].row == misses[i].row) ++j;
        spans.push_back({misses[i].row, i, j});
        i = j;
    }

    // Coalesce sorted unique spans sharing the same 4 KiB/8 KiB page in the same shard!
    struct PageJob {
        int64_t  shard_id;
        uint64_t aligned_off;
        size_t   read_len;
        int32_t  span_beg;
        int32_t  span_end;
    };
    std::vector<PageJob> pages;
    pages.reserve(spans.size());
    for (int32_t u = 0; u < (int32_t)spans.size(); ) {
        const int64_t sid = spans[u].row / shard_rows_;
        const int64_t lr  = spans[u].row % shard_rows_;
        const uint64_t bo = shards_[sid].file_offset + (uint64_t)lr * 128ull;
        const uint64_t ao = bo & ~4095ull;
        const size_t rlen = ((bo - ao + 128ull) > 4096ull) ? 8192ull : 4096ull;
        int32_t v = u + 1;
        while (v < (int32_t)spans.size()) {
            const int64_t sid2 = spans[v].row / shard_rows_;
            if (sid2 != sid) break;
            const int64_t lr2 = spans[v].row % shard_rows_;
            const uint64_t bo2 = shards_[sid2].file_offset + (uint64_t)lr2 * 128ull;
            if (bo2 < ao || bo2 + 128ull > ao + rlen) break;
            ++v;
        }
        pages.push_back({sid, ao, rlen, u, v});
        u = v;
    }

    const int n_pages = (int)pages.size();
    static const int ple_max_thr = []() {
        const char* e = std::getenv("PICO_PLE_THREADS");
        return e ? std::max(1, std::atoi(e)) : 8; // 8 blocking std::thread pread (0% GOMP spin & 0 CPU contention w/ GPU!)
    }();
    static const int ple_c0_thr = []() {
        const char* e = std::getenv("PICO_PLE_C0_THREADS");
        return e ? std::max(1, std::atoi(e)) : 32; // Higher QD for synchronous Chunk-0 (T<=4096) while GPU waits
    }();
    const bool do_backfill = use_cache && (T < 256);
    std::vector<uint8_t> demand_fp8;
    std::vector<uint8_t> demand_ok;
    if (use_cache && !do_backfill) {
        demand_fp8.resize(spans.size() * 128ull);
        demand_ok.assign(spans.size(), 0);
    }
    const int target_thr = do_backfill ? 8 : ((ple_c0_thr > 0 && T <= 4096) ? ple_c0_thr : ple_max_thr);
    const int n_threads = std::min(target_thr, n_pages);
    std::atomic<int> next_p{0};
    auto worker_fn = [&]() {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];
        for (;;) {
            const int p0 = next_p.fetch_add(4, std::memory_order_relaxed);
            if (p0 >= n_pages) break;
            const int p1 = std::min(p0 + 4, n_pages);
            for (int p = p0; p < p1; ++p) {
                const PageJob& pj = pages[p];
                const ShardLoc& loc = shards_[pj.shard_id];
                const int fd = fds_[loc.fd_idx];
                ssize_t r = ::pread(fd, bounce, pj.read_len, (off_t)pj.aligned_off);

                for (int32_t u = pj.span_beg; u < pj.span_end; ++u) {
                    const int64_t gr = spans[u].row;
                    const int64_t lr = gr % shard_rows_;
                    const uint64_t in_off = (loc.file_offset + (uint64_t)lr * 128ull) - pj.aligned_off;
                    uint8_t zero128[128];
                    const uint8_t* src_fp8 = nullptr;
                    if (r < (ssize_t)(in_off + 128ull)) {
                        std::memset(zero128, 0, 128);
                        src_fp8 = zero128;
                    } else {
                        src_fp8 = bounce + in_off;
                        if (do_backfill) {
                            cache_insert(gr, src_fp8, /*is_demand=*/true);
                        } else if (use_cache) {
                            std::memcpy(demand_fp8.data() + (size_t)u * 128ull, src_fp8, 128);
                            demand_ok[u] = 1;
                        }
                    }
                    for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
                    for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                        std::memcpy(out_bf16 + (size_t)misses[k].job * 128, tmp_bf16, 128 * sizeof(uint16_t));
                    }
                }
                if (do_backfill && r >= 128) {
                    backfill_page_to_cache(pj.shard_id, pj.aligned_off, (size_t)r, bounce, /*demand_row=*/-1);
                }
            }
        }
    };
    if (n_threads <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t)(n_threads - 1));
        for (int th = 1; th < n_threads; ++th) workers.emplace_back(worker_fn);
        worker_fn();
        for (auto& w : workers) w.join();
    }
    if (use_cache && !do_backfill) {
        const int n_sp = (int)spans.size();
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int u = 0; u < n_sp; ++u) {
            if (demand_ok[u]) cache_insert(spans[u].row, demand_fp8.data() + (size_t)u * 128ull, /*is_demand=*/true);
        }
    }
}

void PleDiskReader::lookup_bf16_batch(int B,
                                      const int32_t prev_tokens[][2],
                                      const int32_t* input_ids_flat,
                                      int blk,
                                      uint16_t* out_bf16_flat) const {
    if (B <= 0 || blk <= 0) return;
    if (B == 1) {
        lookup_bf16(prev_tokens[0], input_ids_flat, blk, out_bf16_flat);
        return;
    }
    const int T_tot = B * blk;
    const int total_reads = T_tot * 16;
    std::vector<int64_t> rows((size_t)total_reads);
    for (int b = 0; b < B; ++b) {
        compute_ngram_rows(prev_tokens[b],
                           input_ids_flat + (size_t)b * blk,
                           blk,
                           rows.data() + (size_t)b * blk * 16);
    }

    const bool use_cache = (cache_sets_ > 0);
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        for (int job = 0; job < total_reads; ++job) {
            uint8_t local_fp8[128];
            if (cache_probe(rows[job], local_fp8)) {
                is_miss[job] = 0;
                uint16_t* dst = out_bf16_flat + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
            }
        }
    }

    struct MissItem { int64_t row; int32_t job; };
    std::vector<MissItem> misses;
    misses.reserve((size_t)total_reads);
    for (int job = 0; job < total_reads; ++job) {
        if (is_miss[job]) misses.push_back({rows[job], job});
    }
    if (misses.empty()) return;

    std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
        return a.row < b.row;
    });

    struct UniqueSpan { int64_t row; int32_t beg; int32_t end; };
    std::vector<UniqueSpan> spans;
    spans.reserve(misses.size());
    for (int32_t i = 0; i < (int32_t)misses.size(); ) {
        int32_t j = i + 1;
        while (j < (int32_t)misses.size() && misses[j].row == misses[i].row) ++j;
        spans.push_back({misses[i].row, i, j});
        i = j;
    }

    struct PageJob {
        int64_t  shard_id;
        uint64_t aligned_off;
        size_t   read_len;
        int32_t  span_beg;
        int32_t  span_end;
    };
    std::vector<PageJob> pages;
    pages.reserve(spans.size());
    for (int32_t u = 0; u < (int32_t)spans.size(); ) {
        const int64_t sid = spans[u].row / shard_rows_;
        const int64_t lr  = spans[u].row % shard_rows_;
        const uint64_t bo = shards_[sid].file_offset + (uint64_t)lr * 128ull;
        const uint64_t ao = bo & ~4095ull;
        const size_t rlen = ((bo - ao + 128ull) > 4096ull) ? 8192ull : 4096ull;
        int32_t v = u + 1;
        while (v < (int32_t)spans.size()) {
            const int64_t sid2 = spans[v].row / shard_rows_;
            if (sid2 != sid) break;
            const int64_t lr2 = spans[v].row % shard_rows_;
            const uint64_t bo2 = shards_[sid2].file_offset + (uint64_t)lr2 * 128ull;
            if (bo2 < ao || bo2 + 128ull > ao + rlen) break;
            ++v;
        }
        pages.push_back({sid, ao, rlen, u, v});
        u = v;
    }

    const int n_pages = (int)pages.size();
    std::atomic<int> next_p{0};
    auto wfn = [&]() {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];
        for (;;) {
            const int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= n_pages) break;
            const PageJob& pj = pages[p];
            const ShardLoc& loc = shards_[pj.shard_id];
            const int fd = fds_[loc.fd_idx];
            ssize_t r = ::pread(fd, bounce, pj.read_len, (off_t)pj.aligned_off);

            for (int32_t u = pj.span_beg; u < pj.span_end; ++u) {
                const int64_t gr = spans[u].row;
                const int64_t lr = gr % shard_rows_;
                const uint64_t in_off = (loc.file_offset + (uint64_t)lr * 128ull) - pj.aligned_off;
                uint8_t zero128[128];
                const uint8_t* src_fp8 = nullptr;
                if (r < (ssize_t)(in_off + 128ull)) {
                    std::memset(zero128, 0, 128);
                    src_fp8 = zero128;
                } else {
                    src_fp8 = bounce + in_off;
                    if (use_cache) cache_insert(gr, src_fp8, /*is_demand=*/true);
                }
                for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
                for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                    std::memcpy(out_bf16_flat + (size_t)misses[k].job * 128, tmp_bf16, 128 * sizeof(uint16_t));
                }
            }
        }
    };
    run_io_parallel(n_pages, 12, wfn);
}

void PleDiskReader::lookup_bf16_tree_batch(int B,
                                           const int32_t prev_tokens[][2],
                                           const int32_t* tree_tokens_flat,
                                           const int8_t tree_parents[][16],
                                           int tree_N,
                                           uint16_t* out_bf16_flat) const {
    if (B <= 0 || tree_N <= 0) return;
    const int T_tot = B * tree_N;
    const int total_reads = T_tot * 16;
    std::vector<int64_t> rows((size_t)total_reads);
    for (int b = 0; b < B; ++b) {
        compute_ngram_rows_tree(prev_tokens[b],
                                tree_tokens_flat + (size_t)b * tree_N,
                                tree_parents[b],
                                tree_N,
                                rows.data() + (size_t)b * tree_N * 16);
    }

    const bool use_cache = (cache_sets_ > 0);
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        for (int job = 0; job < total_reads; ++job) {
            uint8_t local_fp8[128];
            if (cache_probe(rows[job], local_fp8)) {
                is_miss[job] = 0;
                uint16_t* dst = out_bf16_flat + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
            }
        }
    }

    struct MissItem { int64_t row; int32_t job; };
    std::vector<MissItem> misses;
    misses.reserve((size_t)total_reads);
    for (int job = 0; job < total_reads; ++job) {
        if (is_miss[job]) misses.push_back({rows[job], job});
    }
    if (misses.empty()) return;

    std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
        return a.row < b.row;
    });

    struct UniqueSpan { int64_t row; int32_t beg; int32_t end; };
    std::vector<UniqueSpan> spans;
    spans.reserve(misses.size());
    for (int32_t i = 0; i < (int32_t)misses.size(); ) {
        int32_t j = i + 1;
        while (j < (int32_t)misses.size() && misses[j].row == misses[i].row) ++j;
        spans.push_back({misses[i].row, i, j});
        i = j;
    }

    struct PageJob {
        int64_t  shard_id;
        uint64_t aligned_off;
        size_t   read_len;
        int32_t  span_beg;
        int32_t  span_end;
    };
    std::vector<PageJob> pages;
    pages.reserve(spans.size());
    for (int32_t u = 0; u < (int32_t)spans.size(); ) {
        const int64_t sid = spans[u].row / shard_rows_;
        const int64_t lr  = spans[u].row % shard_rows_;
        const uint64_t bo = shards_[sid].file_offset + (uint64_t)lr * 128ull;
        const uint64_t ao = bo & ~4095ull;
        const size_t rlen = ((bo - ao + 128ull) > 4096ull) ? 8192ull : 4096ull;
        int32_t v = u + 1;
        while (v < (int32_t)spans.size()) {
            const int64_t sid2 = spans[v].row / shard_rows_;
            if (sid2 != sid) break;
            const int64_t lr2 = spans[v].row % shard_rows_;
            const uint64_t bo2 = shards_[sid2].file_offset + (uint64_t)lr2 * 128ull;
            if (bo2 < ao || bo2 + 128ull > ao + rlen) break;
            ++v;
        }
        pages.push_back({sid, ao, rlen, u, v});
        u = v;
    }

    const int n_pages = (int)pages.size();
    std::atomic<int> next_p{0};
    auto wfn = [&]() {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];
        for (;;) {
            const int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= n_pages) break;
            const PageJob& pj = pages[p];
            const ShardLoc& loc = shards_[pj.shard_id];
            const int fd = fds_[loc.fd_idx];
            ssize_t r = ::pread(fd, bounce, pj.read_len, (off_t)pj.aligned_off);

            for (int32_t u = pj.span_beg; u < pj.span_end; ++u) {
                const int64_t gr = spans[u].row;
                const int64_t lr = gr % shard_rows_;
                const uint64_t in_off = (loc.file_offset + (uint64_t)lr * 128ull) - pj.aligned_off;
                uint8_t zero128[128];
                const uint8_t* src_fp8 = nullptr;
                if (r < (ssize_t)(in_off + 128ull)) {
                    std::memset(zero128, 0, 128);
                    src_fp8 = zero128;
                } else {
                    src_fp8 = bounce + in_off;
                    if (use_cache) cache_insert(gr, src_fp8, /*is_demand=*/true);
                }
                for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
                for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                    std::memcpy(out_bf16_flat + (size_t)misses[k].job * 128, tmp_bf16, 128 * sizeof(uint16_t));
                }
            }
        }
    };
    run_io_parallel(n_pages, 12, wfn);
}

void PleDiskReader::warm_cache_roots(int B,
                                     const int32_t prev_tokens[][2],
                                     const int32_t* root_tokens) const {
    if (B <= 0 || cache_sets_ == 0 || !root_tokens) return;
    const int total_reads = B * 16;
    int64_t rows[128]; // max B = 8 -> 128 rows (zero heap alloc!)
    for (int b = 0; b < B; ++b) {
        compute_ngram_rows(prev_tokens[b], &root_tokens[b], 1, rows + b * 16);
    }

    int64_t miss_rows[128];
    int n_miss = 0;
    for (int j = 0; j < total_reads; ++j) {
        if (!cache_has(rows[j])) miss_rows[n_miss++] = rows[j];
    }
    if (n_miss == 0) return;

    std::sort(miss_rows, miss_rows + n_miss);
    int n_uniq = 0;
    for (int i = 0; i < n_miss; ++i) {
        if (i == 0 || miss_rows[i] != miss_rows[i - 1]) miss_rows[n_uniq++] = miss_rows[i];
    }

    struct PageJob {
        int64_t  shard_id;
        uint64_t aligned_off;
        size_t   read_len;
        int32_t  u_beg;
        int32_t  u_end;
    };
    PageJob pages[128];
    int n_pages = 0;
    for (int u = 0; u < n_uniq; ) {
        const int64_t sid = miss_rows[u] / shard_rows_;
        const int64_t lr  = miss_rows[u] % shard_rows_;
        const uint64_t bo = shards_[sid].file_offset + (uint64_t)lr * 128ull;
        const uint64_t ao = bo & ~4095ull;
        const size_t rlen = ((bo - ao + 128ull) > 4096ull) ? 8192ull : 4096ull;
        int v = u + 1;
        while (v < n_uniq) {
            const int64_t sid2 = miss_rows[v] / shard_rows_;
            if (sid2 != sid) break;
            const int64_t lr2 = miss_rows[v] % shard_rows_;
            const uint64_t bo2 = shards_[sid2].file_offset + (uint64_t)lr2 * 128ull;
            if (bo2 < ao || bo2 + 128ull > ao + rlen) break;
            ++v;
        }
        pages[n_pages++] = {sid, ao, rlen, u, v};
        u = v;
    }

    std::atomic<int> next_p{0};
    auto wfn = [&]() {
        alignas(4096) uint8_t bounce[8192];
        for (;;) {
            const int p = next_p.fetch_add(1, std::memory_order_relaxed);
            if (p >= n_pages) break;
            const PageJob& pj = pages[p];
            const ShardLoc& loc = shards_[pj.shard_id];
            const int fd = fds_[loc.fd_idx];
            ssize_t r = ::pread(fd, bounce, pj.read_len, (off_t)pj.aligned_off);
            for (int u = pj.u_beg; u < pj.u_end; ++u) {
                const int64_t gr = miss_rows[u];
                const int64_t lr = gr % shard_rows_;
                const uint64_t in_off = (loc.file_offset + (uint64_t)lr * 128ull) - pj.aligned_off;
                if (r >= (ssize_t)(in_off + 128ull)) {
                    cache_insert(gr, bounce + in_off, /*is_demand=*/true);
                }
            }
        }
    };
    run_io_parallel(n_pages, 12, wfn);
}

void PleDiskReader::lookup_bf16_varlen(const VarlenSlice* slices, int n_slices) const {
    if (!slices || n_slices <= 0) return;
    int T_tot = 0;
    for (int i = 0; i < n_slices; ++i) {
        if (slices[i].out_bf16 != nullptr && slices[i].len > 0) T_tot += slices[i].len;
    }
    if (T_tot <= 0) return;

    const int total_reads = T_tot * 16;
    std::vector<int64_t>   rows((size_t)total_reads);
    std::vector<uint16_t*> dsts((size_t)total_reads);
    int job_cur = 0;
    for (int i = 0; i < n_slices; ++i) {
        const VarlenSlice& sl = slices[i];
        if (!sl.out_bf16 || sl.len <= 0) continue;
        const int n_reads = sl.len * 16;
        if (sl.tree_parents) {
            compute_ngram_rows_tree(sl.prev_tokens, sl.input_ids, sl.tree_parents, sl.len, rows.data() + job_cur);
        } else {
            compute_ngram_rows(sl.prev_tokens, sl.input_ids, sl.len, rows.data() + job_cur);
        }
        for (int j = 0; j < n_reads; ++j) {
            dsts[job_cur + j] = sl.out_bf16 + (size_t)j * 128;
        }
        job_cur += n_reads;
    }

    const bool use_cache = (cache_sets_ > 0);
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        if (T_tot <= 32) {
            uint8_t local_fp8[128];
            for (int job = 0; job < total_reads; ++job) {
                if (cache_probe(rows[job], local_fp8)) {
                    uint16_t* dst = dsts[job];
                    for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
                    is_miss[job] = 0;
                }
            }
        } else {
            #pragma omp parallel for num_threads(8) schedule(static)
            for (int job = 0; job < total_reads; ++job) {
                uint8_t local_fp8[128];
                if (cache_probe(rows[job], local_fp8)) {
                    uint16_t* dst = dsts[job];
                    for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
                    is_miss[job] = 0;
                }
            }
        }
    }

    struct MissItem { int64_t row; int32_t job; };
    std::vector<MissItem> misses;
    misses.reserve((size_t)total_reads);
    for (int job = 0; job < total_reads; ++job) {
        if (is_miss[job]) misses.push_back({rows[job], job});
    }
    if (misses.empty()) return;

    std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
        return a.row < b.row;
    });

    struct UniqueSpan { int64_t row; int32_t beg; int32_t end; };
    std::vector<UniqueSpan> spans;
    spans.reserve(misses.size());
    for (int32_t i = 0; i < (int32_t)misses.size(); ) {
        int32_t j = i + 1;
        while (j < (int32_t)misses.size() && misses[j].row == misses[i].row) ++j;
        spans.push_back({misses[i].row, i, j});
        i = j;
    }

    struct PageJob {
        int64_t  shard_id;
        uint64_t aligned_off;
        size_t   read_len;
        int32_t  span_beg;
        int32_t  span_end;
    };
    std::vector<PageJob> pages;
    pages.reserve(spans.size());
    for (int32_t u = 0; u < (int32_t)spans.size(); ) {
        const int64_t sid = spans[u].row / shard_rows_;
        const int64_t lr  = spans[u].row % shard_rows_;
        const uint64_t bo = shards_[sid].file_offset + (uint64_t)lr * 128ull;
        const uint64_t ao = bo & ~4095ull;
        const size_t rlen = ((bo - ao + 128ull) > 4096ull) ? 8192ull : 4096ull;
        int32_t v = u + 1;
        while (v < (int32_t)spans.size()) {
            const int64_t sid2 = spans[v].row / shard_rows_;
            if (sid2 != sid) break;
            const int64_t lr2 = spans[v].row % shard_rows_;
            const uint64_t bo2 = shards_[sid2].file_offset + (uint64_t)lr2 * 128ull;
            if (bo2 < ao || bo2 + 128ull > ao + rlen) break;
            ++v;
        }
        pages.push_back({sid, ao, rlen, u, v});
        u = v;
    }

    const int n_pages = (int)pages.size();
    static const int ple_c0_thr = []() {
        const char* e = std::getenv("PICO_PLE_C0_THREADS");
        return e ? std::max(1, std::atoi(e)) : 32;
    }();
    static const int ple_max_thr = []() {
        const char* e = std::getenv("PICO_PLE_THREADS");
        return e ? std::max(1, std::atoi(e)) : 8;
    }();
    const bool do_backfill = use_cache && (T_tot < 256);
    std::vector<uint8_t> demand_fp8;
    std::vector<uint8_t> demand_ok;
    if (use_cache && !do_backfill) {
        demand_fp8.resize(spans.size() * 128ull);
        demand_ok.assign(spans.size(), 0);
    }
    const int target_thr = do_backfill ? 8 : ((ple_c0_thr > 0 && T_tot <= 6144) ? ple_c0_thr : ple_max_thr);
    const int n_threads  = std::min(target_thr, n_pages);
    std::atomic<int> next_p{0};
    auto worker_fn = [&]() {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];
        for (;;) {
            const int p0 = next_p.fetch_add(4, std::memory_order_relaxed);
            if (p0 >= n_pages) break;
            const int p1 = std::min(p0 + 4, n_pages);
            for (int p = p0; p < p1; ++p) {
                const PageJob& pj = pages[p];
                const ShardLoc& loc = shards_[pj.shard_id];
                const int fd = fds_[loc.fd_idx];
                ssize_t r = ::pread(fd, bounce, pj.read_len, (off_t)pj.aligned_off);
                for (int32_t u = pj.span_beg; u < pj.span_end; ++u) {
                    const int64_t gr = spans[u].row;
                    const int64_t lr = gr % shard_rows_;
                    const uint64_t in_off = (loc.file_offset + (uint64_t)lr * 128ull) - pj.aligned_off;
                    uint8_t zero128[128];
                    const uint8_t* src_fp8 = nullptr;
                    if (r < (ssize_t)(in_off + 128ull)) {
                        std::memset(zero128, 0, 128);
                        src_fp8 = zero128;
                    } else {
                        src_fp8 = bounce + in_off;
                        if (do_backfill) {
                            cache_insert(gr, src_fp8, /*is_demand=*/true);
                        } else if (use_cache) {
                            std::memcpy(demand_fp8.data() + (size_t)u * 128ull, src_fp8, 128);
                            demand_ok[u] = 1;
                        }
                    }
                    for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
                    for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                        std::memcpy(dsts[misses[k].job], tmp_bf16, 128 * sizeof(uint16_t));
                    }
                }
                if (do_backfill && r >= 128) {
                    backfill_page_to_cache(pj.shard_id, pj.aligned_off, (size_t)r, bounce, /*demand_row=*/-1);
                }
            }
        }
    };
    if (n_threads <= 1) {
        worker_fn();
    } else {
        std::vector<std::thread> workers;
        workers.reserve((size_t)(n_threads - 1));
        for (int th = 1; th < n_threads; ++th) workers.emplace_back(worker_fn);
        worker_fn();
        for (auto& w : workers) w.join();
    }
    if (use_cache && !do_backfill) {
        const int n_sp = (int)spans.size();
        #pragma omp parallel for num_threads(8) schedule(static)
        for (int u = 0; u < n_sp; ++u) {
            if (demand_ok[u]) cache_insert(spans[u].row, demand_fp8.data() + (size_t)u * 128ull, /*is_demand=*/true);
        }
    }
}

} // namespace pico
