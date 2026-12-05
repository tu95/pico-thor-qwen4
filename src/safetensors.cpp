#include "safetensors.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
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
PleDiskReader::~PleDiskReader() {
    for (int fd : fds_) {
        if (fd >= 0) ::close(fd);
    }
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
    cache_tags_.assign(kCacheSlots, -1);
    cache_data_.resize(kCacheSlots * 128ull);
    for (size_t i = 0; i < kCacheStripes; ++i) cache_locks_[i].clear();
    return true;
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

void PleDiskReader::lookup_bf16(const int32_t prev_tokens[2],
                                const int32_t* input_ids,
                                int T,
                                uint16_t* out_bf16) const {
    if (T <= 0) return;
    const int total_reads = T * 16;
    std::vector<int64_t> rows((size_t)total_reads);
    compute_ngram_rows(prev_tokens, input_ids, T, rows.data());
    const bool use_cache = !cache_tags_.empty();

    auto do_pread_row = [&](int64_t global_row, uint8_t* bounce, const uint8_t*& src_fp8) {
        const int64_t shard_id = global_row / shard_rows_;
        const int64_t local_row = global_row % shard_rows_;
        const ShardLoc& loc = shards_[shard_id];
        const uint64_t byte_off = loc.file_offset + (uint64_t)local_row * 128ull;
        const int fd = fds_[loc.fd_idx];

        if (fd_direct_[loc.fd_idx]) {
            const uint64_t aligned_off = byte_off & ~4095ull;
            const uint64_t in_off = byte_off - aligned_off;
            const size_t read_len = ((in_off + 128ull) > 4096ull) ? 8192ull : 4096ull;
            ssize_t r = ::pread(fd, bounce, read_len, (off_t)aligned_off);
            if (r < (ssize_t)(in_off + 128ull)) {
                std::memset(bounce, 0, 128);
                src_fp8 = bounce;
            } else {
                src_fp8 = bounce + in_off;
            }
        } else {
            ssize_t r = ::pread(fd, bounce, 128, (off_t)byte_off);
            if (r < 128) std::memset(bounce, 0, 128);
            src_fp8 = bounce;
        }
    };

    // Fast small-T path (decode/verify T <= 16): low thread-launch overhead, direct parallel cache+pread
    if (T <= 16) {
        const int n_threads = std::min(32, total_reads);
        #pragma omp parallel num_threads(n_threads)
        {
            alignas(4096) uint8_t bounce[8192];
            uint8_t local_fp8[128];

            #pragma omp for schedule(dynamic, 2)
            for (int job = 0; job < total_reads; ++job) {
                const int64_t global_row = rows[job];
                const uint8_t* src_fp8 = nullptr;
                size_t slot = 0, stripe = 0;
                if (use_cache) {
                    uint64_t hk = (uint64_t)global_row * 0x9E3779B97F4A7C15ull;
                    slot = (size_t)((hk ^ (hk >> 23)) & (kCacheSlots - 1));
                    stripe = slot & (kCacheStripes - 1);
                    while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
                    if (cache_tags_[slot] == global_row) {
                        std::memcpy(local_fp8, cache_data_.data() + slot * 128ull, 128);
                        src_fp8 = local_fp8;
                    }
                    cache_locks_[stripe].clear(std::memory_order_release);
                }
                if (!src_fp8) {
                    do_pread_row(global_row, bounce, src_fp8);
                    if (use_cache) {
                        while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
                        cache_tags_[slot] = global_row;
                        std::memcpy(cache_data_.data() + slot * 128ull, src_fp8, 128);
                        cache_locks_[stripe].clear(std::memory_order_release);
                    }
                }
                uint16_t* dst = out_bf16 + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[src_fp8[d]];
            }
        }
        return;
    }

    // Prefill path (T > 16):
    //   1) Parallel cache probe (fills hits immediately)
    //   2) Deduplicate & sort misses by global_row (eliminates duplicate NVMe reads + maximizes LBA locality!)
    //   3) 64-thread O_DIRECT pread of unique rows only + cache insert + scatter-dequant!
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        #pragma omp parallel for num_threads(16) schedule(static)
        for (int job = 0; job < total_reads; ++job) {
            const int64_t global_row = rows[job];
            uint64_t hk = (uint64_t)global_row * 0x9E3779B97F4A7C15ull;
            size_t slot = (size_t)((hk ^ (hk >> 23)) & (kCacheSlots - 1));
            size_t stripe = slot & (kCacheStripes - 1);
            uint8_t local_fp8[128];
            bool hit = false;
            while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
            if (cache_tags_[slot] == global_row) {
                std::memcpy(local_fp8, cache_data_.data() + slot * 128ull, 128);
                hit = true;
            }
            cache_locks_[stripe].clear(std::memory_order_release);
            if (hit) {
                is_miss[job] = 0;
                uint16_t* dst = out_bf16 + (size_t)job * 128;
                for (int d = 0; d < 128; ++d) dst[d] = fp8_to_bf16_lut_[local_fp8[d]];
            }
        }
    }

    struct MissItem {
        int64_t row;
        int32_t job;
    };
    std::vector<MissItem> misses;
    misses.reserve((size_t)total_reads);
    for (int job = 0; job < total_reads; ++job) {
        if (is_miss[job]) misses.push_back({rows[job], job});
    }
    if (misses.empty()) return;

    std::sort(misses.begin(), misses.end(), [](const MissItem& a, const MissItem& b) {
        return a.row < b.row;
    });

    struct UniqueSpan {
        int64_t row;
        int32_t beg;
        int32_t end;
    };
    std::vector<UniqueSpan> spans;
    spans.reserve(misses.size());
    for (int32_t i = 0; i < (int32_t)misses.size(); ) {
        int32_t j = i + 1;
        while (j < (int32_t)misses.size() && misses[j].row == misses[i].row) ++j;
        spans.push_back({misses[i].row, i, j});
        i = j;
    }

    const int n_unique = (int)spans.size();
    const int n_threads = std::min(64, n_unique);
    #pragma omp parallel num_threads(n_threads)
    {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];

        #pragma omp for schedule(dynamic, 4)
        for (int u = 0; u < n_unique; ++u) {
            const int64_t global_row = spans[u].row;
            const uint8_t* src_fp8 = nullptr;
            do_pread_row(global_row, bounce, src_fp8);

            if (use_cache) {
                uint64_t hk = (uint64_t)global_row * 0x9E3779B97F4A7C15ull;
                size_t slot = (size_t)((hk ^ (hk >> 23)) & (kCacheSlots - 1));
                size_t stripe = slot & (kCacheStripes - 1);
                while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
                cache_tags_[slot] = global_row;
                std::memcpy(cache_data_.data() + slot * 128ull, src_fp8, 128);
                cache_locks_[stripe].clear(std::memory_order_release);
            }
            for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
            for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                std::memcpy(out_bf16 + (size_t)misses[k].job * 128, tmp_bf16, 128 * sizeof(uint16_t));
            }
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

    const bool use_cache = !cache_tags_.empty();
    std::vector<uint8_t> is_miss((size_t)total_reads, 1);
    if (use_cache) {
        for (int job = 0; job < total_reads; ++job) {
            const int64_t global_row = rows[job];
            uint64_t hk = (uint64_t)global_row * 0x9E3779B97F4A7C15ull;
            size_t slot = (size_t)((hk ^ (hk >> 23)) & (kCacheSlots - 1));
            size_t stripe = slot & (kCacheStripes - 1);
            uint8_t local_fp8[128];
            bool hit = false;
            while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
            if (cache_tags_[slot] == global_row) {
                std::memcpy(local_fp8, cache_data_.data() + slot * 128ull, 128);
                hit = true;
            }
            cache_locks_[stripe].clear(std::memory_order_release);
            if (hit) {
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

    const int n_unique = (int)spans.size();
    const int n_threads = std::min(32, n_unique);
    #pragma omp parallel num_threads(n_threads)
    {
        alignas(4096) uint8_t bounce[8192];
        uint16_t tmp_bf16[128];

        #pragma omp for schedule(dynamic, 2)
        for (int u = 0; u < n_unique; ++u) {
            const int64_t global_row = spans[u].row;
            const int64_t shard_id   = global_row / shard_rows_;
            const int64_t local_row  = global_row % shard_rows_;
            const ShardLoc& loc      = shards_[shard_id];
            const uint64_t byte_off  = loc.file_offset + (uint64_t)local_row * 128ull;
            const int fd             = fds_[loc.fd_idx];
            const uint8_t* src_fp8   = nullptr;

            if (fd_direct_[loc.fd_idx]) {
                const uint64_t aligned_off = byte_off & ~4095ull;
                const uint64_t in_off      = byte_off - aligned_off;
                const size_t read_len      = ((in_off + 128ull) > 4096ull) ? 8192ull : 4096ull;
                ssize_t r = ::pread(fd, bounce, read_len, (off_t)aligned_off);
                if (r < (ssize_t)(in_off + 128ull)) { std::memset(bounce, 0, 128); src_fp8 = bounce; }
                else src_fp8 = bounce + in_off;
            } else {
                ssize_t r = ::pread(fd, bounce, 128, (off_t)byte_off);
                if (r < 128) std::memset(bounce, 0, 128);
                src_fp8 = bounce;
            }

            if (use_cache) {
                uint64_t hk = (uint64_t)global_row * 0x9E3779B97F4A7C15ull;
                size_t slot = (size_t)((hk ^ (hk >> 23)) & (kCacheSlots - 1));
                size_t stripe = slot & (kCacheStripes - 1);
                while (cache_locks_[stripe].test_and_set(std::memory_order_acquire)) {}
                cache_tags_[slot] = global_row;
                std::memcpy(cache_data_.data() + slot * 128ull, src_fp8, 128);
                cache_locks_[stripe].clear(std::memory_order_release);
            }
            for (int d = 0; d < 128; ++d) tmp_bf16[d] = fp8_to_bf16_lut_[src_fp8[d]];
            for (int32_t k = spans[u].beg; k < spans[u].end; ++k) {
                std::memcpy(out_bf16_flat + (size_t)misses[k].job * 128, tmp_bf16, 128 * sizeof(uint16_t));
            }
        }
    }
}

} // namespace pico
