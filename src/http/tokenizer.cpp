#include "tokenizer.hpp"
#include "unicode_tables.hpp"

#include "../../third_party/json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace pico_http {

namespace {

// Decode one UTF-8 codepoint starting at s[pos]. Returns byte length (1..4).
// On invalid UTF-8 sequences, advances 1 byte and sets cp = 0xFFFD.
inline size_t decode_utf8(const char* s, size_t n, size_t pos, uint32_t& cp) {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        cp = b0;
        return 1;
    }
    if ((b0 & 0xE0u) == 0xC0u) {
        if (pos + 1 < n) {
            uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            if ((b1 & 0xC0u) == 0x80u) {
                uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
                if (v >= 0x80u) {
                    cp = v;
                    return 2;
                }
            }
        }
        cp = 0xFFFDu;
        return 1;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if (pos + 2 < n) {
            uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
                uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
                if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) {
                    cp = v;
                    return 3;
                }
            }
        }
        cp = 0xFFFDu;
        return 1;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if (pos + 3 < n) {
            uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
            uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
            uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
            if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
                uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                             ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
                if (v >= 0x10000u && v <= 0x10FFFFu) {
                    cp = v;
                    return 4;
                }
            }
        }
        cp = 0xFFFDu;
        return 1;
    }
    cp = 0xFFFDu;
    return 1;
}

inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? static_cast<char>(c + ('a' - 'A')) : c;
}

inline bool is_non_space_non_lmn(uint32_t cp) {
    return !unicode::is_S(cp) && !unicode::is_L(cp) && !unicode::is_M(cp) && !unicode::is_N(cp);
}

bool decode_base64_token(std::string_view in, std::string& out) {
    static constexpr std::array<int8_t, 256> kDec = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int c = 'A'; c <= 'Z'; ++c) t[c] = static_cast<int8_t>(c - 'A');
        for (int c = 'a'; c <= 'z'; ++c) t[c] = static_cast<int8_t>(c - 'a' + 26);
        for (int c = '0'; c <= '9'; ++c) t[c] = static_cast<int8_t>(c - '0' + 52);
        t['+'] = 62;
        t['/'] = 63;
        return t;
    }();
    out.clear();
    out.reserve((in.size() * 3) / 4 + 2);
    uint32_t val = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((val >> bits) & 0xFFu));
        }
    }
    return true;
}

}  // namespace

// ============================================================================
// IncrementalUTF8Decoder
// ============================================================================
std::string IncrementalUTF8Decoder::feed(std::string_view bytes) {
    if (bytes.empty()) return {};
    buf_.append(bytes.data(), bytes.size());

    std::string out;
    out.reserve(buf_.size());

    size_t i = 0;
    const size_t n = buf_.size();
    while (i < n) {
        uint8_t b0 = static_cast<uint8_t>(buf_[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            i += 1;
            continue;
        }
        size_t need = 0;
        if ((b0 & 0xE0u) == 0xC0u) need = 2;
        else if ((b0 & 0xF0u) == 0xE0u) need = 3;
        else if ((b0 & 0xF8u) == 0xF0u) need = 4;
        else {
            // Invalid leading byte -> U+FFFD
            out.append("\xEF\xBF\xBD", 3);
            i += 1;
            continue;
        }

        if (i + need > n) {
            // Check whether existing continuation bytes are valid; if any is invalid, emit U+FFFD now
            bool valid_prefix = true;
            for (size_t k = 1; i + k < n; ++k) {
                if ((static_cast<uint8_t>(buf_[i + k]) & 0xC0u) != 0x80u) {
                    valid_prefix = false;
                    break;
                }
            }
            if (valid_prefix) {
                break;  // Wait for more bytes
            }
            out.append("\xEF\xBF\xBD", 3);
            i += 1;
            continue;
        }

        uint32_t cp = 0;
        size_t adv = decode_utf8(buf_.data(), n, i, cp);
        if (adv == need && cp != 0xFFFDu) {
            out.append(buf_.data() + i, need);
            i += need;
        } else {
            out.append("\xEF\xBF\xBD", 3);
            i += 1;
        }
    }

    if (i > 0) {
        buf_.erase(0, i);
    }
    return out;
}

std::string IncrementalUTF8Decoder::flush() {
    if (buf_.empty()) return {};
    std::string out;
    // Any remaining bytes are incomplete or invalid UTF-8 -> emit U+FFFD
    out.append("\xEF\xBF\xBD", 3);
    buf_.clear();
    return out;
}

// ============================================================================
// Qwen4Tokenizer
// ============================================================================
uint64_t Qwen4Tokenizer::hash_bytes(const char* data, size_t len) {
    // 64-bit FNV-1a + Murmur3 finalizer (fast and collision-free on short tokens)
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint8_t>(data[i]);
        h *= 1099511628211ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

void Qwen4Tokenizer::insert_rank(uint32_t offset, uint16_t len, int32_t rank) {
    uint64_t h = hash_bytes(arena_.data() + offset, len);
    size_t idx = static_cast<size_t>(h) & table_mask_;
    while (table_[idx].used) {
        idx = (idx + 1) & table_mask_;
    }
    table_[idx].offset = offset;
    table_[idx].len = len;
    table_[idx].used = 1;
    table_[idx].rank = rank;
}

int32_t Qwen4Tokenizer::lookup_rank(const char* data, size_t len) const {
    if (len > 0xFFFFu || table_.empty()) return -1;
    uint64_t h = hash_bytes(data, len);
    size_t idx = static_cast<size_t>(h) & table_mask_;
    while (table_[idx].used) {
        const auto& e = table_[idx];
        if (e.len == len && std::memcmp(arena_.data() + e.offset, data, len) == 0) {
            return e.rank;
        }
        idx = (idx + 1) & table_mask_;
    }
    return -1;
}

void Qwen4Tokenizer::load(const std::string& model_dir) {
    const std::string tiktoken_path = model_dir + "/tiktoken.model";
    std::ifstream in(tiktoken_path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open " + tiktoken_path);
    }

    // Read whole file into memory for fast parsing (~4 MB)
    in.seekg(0, std::ios::end);
    const std::streamoff fsize = in.tellg();
    in.seekg(0, std::ios::beg);
    std::string raw(static_cast<size_t>(fsize), '\0');
    if (fsize > 0) {
        in.read(raw.data(), fsize);
    }

    // Count lines to size hash table cleanly
    size_t line_est = 0;
    for (char c : raw) {
        if (c == '\n') ++line_est;
    }
    size_t cap = 1;
    while (cap < (line_est + 1024) * 2) cap <<= 1;

    arena_.clear();
    arena_.reserve(raw.size());
    table_.assign(cap, HashEntry{});
    table_mask_ = cap - 1;
    num_merges_ = 0;
    id_to_slice_.clear();
    id_to_slice_.reserve(line_est + 512);
    is_special_.clear();

    std::string decoded;
    size_t pos = 0;
    const size_t n = raw.size();
    while (pos < n) {
        size_t eol = raw.find('\n', pos);
        if (eol == std::string::npos) eol = n;
        size_t line_end = eol;
        if (line_end > pos && raw[line_end - 1] == '\r') --line_end;
        if (line_end > pos) {
            size_t sp = raw.find(' ', pos);
            if (sp != std::string::npos && sp < line_end) {
                std::string_view b64(raw.data() + pos, sp - pos);
                std::string_view rstr(raw.data() + sp + 1, line_end - sp - 1);
                if (!decode_base64_token(b64, decoded)) {
                    throw std::runtime_error("invalid base64 in tiktoken.model");
                }
                int32_t rank = 0;
                for (char ch : rstr) {
                    if (ch >= '0' && ch <= '9') {
                        rank = rank * 10 + (ch - '0');
                    }
                }
                const uint32_t off = static_cast<uint32_t>(arena_.size());
                const uint32_t len = static_cast<uint32_t>(decoded.size());
                arena_.insert(arena_.end(), decoded.begin(), decoded.end());
                insert_rank(off, static_cast<uint16_t>(len), rank);
                if (static_cast<size_t>(rank) >= id_to_slice_.size()) {
                    id_to_slice_.resize(static_cast<size_t>(rank) + 1);
                }
                id_to_slice_[static_cast<size_t>(rank)] = Slice{off, len};
                ++num_merges_;
            }
        }
        pos = eol + 1;
    }

    // Load special tokens from tokenizer_config.json (fallback to canonical Qwen4 specials)
    special_list_.clear();
    special_map_.clear();
    const std::string cfg_path = model_dir + "/tokenizer_config.json";
    std::ifstream cfg_in(cfg_path);
    if (cfg_in) {
        auto cfg = nlohmann::json::parse(cfg_in);
        if (cfg.contains("added_tokens_decoder") && cfg["added_tokens_decoder"].is_object()) {
            for (auto& [k, v] : cfg["added_tokens_decoder"].items()) {
                int32_t id = std::stoi(k);
                std::string content = v.value("content", "");
                if (!content.empty()) {
                    special_list_.push_back(SpecialEntry{std::move(content), id});
                }
            }
        }
    }
    if (special_list_.empty()) {
        // Fallback minimal Qwen4 specials if tokenizer_config.json is unavailable
        special_list_ = {
            {"<|endoftext|>", TOK_ENDOFTEXT},
            {"<|im_start|>", TOK_IM_START},
            {"<|im_end|>", TOK_IM_END},
            {"<|vision_start|>", TOK_VISION_START},
            {"<|vision_end|>", TOK_VISION_END},
            {"<|image_pad|>", TOK_IMAGE_PAD},
            {"<|video_pad|>", TOK_VIDEO_PAD},
            {"<tool_call>", TOK_TOOL_CALL_O},
            {"</tool_call>", TOK_TOOL_CALL_C},
            {"<tool_response>", TOK_TOOL_RESP_O},
            {"</tool_response>", TOK_TOOL_RESP_C},
            {"<think>", TOK_THINK_O},
            {"</think>", TOK_THINK_C},
        };
    }

    // Sort special tokens by id ascending for deterministic iteration
    std::sort(special_list_.begin(), special_list_.end(),
              [](const SpecialEntry& a, const SpecialEntry& b) { return a.id < b.id; });

    int32_t max_id = static_cast<int32_t>(id_to_slice_.size()) - 1;
    for (const auto& sp : special_list_) {
        if (sp.id > max_id) max_id = sp.id;
    }
    id_to_slice_.resize(static_cast<size_t>(max_id) + 1);
    is_special_.assign(static_cast<size_t>(max_id) + 1, 0);

    special_by_first_.assign(256, {});
    for (size_t i = 0; i < special_list_.size(); ++i) {
        const auto& sp = special_list_[i];
        const uint32_t off = static_cast<uint32_t>(arena_.size());
        const uint32_t len = static_cast<uint32_t>(sp.text.size());
        arena_.insert(arena_.end(), sp.text.begin(), sp.text.end());
        id_to_slice_[static_cast<size_t>(sp.id)] = Slice{off, len};
        is_special_[static_cast<size_t>(sp.id)] = 1;
        special_map_[sp.text] = sp.id;
        special_by_first_[static_cast<uint8_t>(sp.text[0])].push_back(i);
    }

    // Sort each first-byte bucket longest-first so prefix overlaps match greedily
    for (auto& bucket : special_by_first_) {
        std::sort(bucket.begin(), bucket.end(), [this](size_t a, size_t b) {
            return special_list_[a].text.size() > special_list_[b].text.size();
        });
    }
}

int32_t Qwen4Tokenizer::special_token_id(std::string_view s) const {
    auto it = special_map_.find(std::string(s));
    return it == special_map_.end() ? -1 : it->second;
}

std::string_view Qwen4Tokenizer::decode_token_bytes(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_slice_.size()) return {};
    const auto& sl = id_to_slice_[static_cast<size_t>(id)];
    if (sl.len == 0) return {};
    return std::string_view(arena_.data() + sl.offset, sl.len);
}

std::string Qwen4Tokenizer::decode_span(const int32_t* ids, size_t n, bool skip_special) const {
    std::string out;
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        int32_t id = ids[i];
        if (skip_special && is_special_id(id)) continue;
        std::string_view sv = decode_token_bytes(id);
        out.append(sv.data(), sv.size());
    }
    return out;
}

// ============================================================================
// Exact 7-branch QWEN4_PAT_STR UTF-8 Pre-Tokenizer:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// ============================================================================
void Qwen4Tokenizer::pretokenize_spans(std::string_view text,
                                       std::vector<std::pair<uint32_t, uint32_t>>& out) {
    out.clear();
    const char* s = text.data();
    const size_t n = text.size();
    out.reserve(n / 3 + 8);

    size_t pos = 0;
    while (pos < n) {
        const size_t start = pos;
        uint32_t cp = 0;
        const size_t clen = decode_utf8(s, n, pos, cp);

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cp == '\'' && pos + 1 < n) {
            char c1 = ascii_lower(s[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2;
                out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
                continue;
            }
            if (pos + 2 < n) {
                char c2 = ascii_lower(s[pos + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
                    (c1 == 'l' && c2 == 'l')) {
                    pos += 3;
                    out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
                    continue;
                }
            }
        }

        // Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        const bool is_lm = unicode::is_L(cp) || unicode::is_M(cp);
        bool branch2 = false;
        size_t p2 = pos;
        if (cp != '\r' && cp != '\n' && !unicode::is_L(cp) && !unicode::is_N(cp)) {
            if (pos + clen < n) {
                uint32_t cp2 = 0;
                size_t l2 = decode_utf8(s, n, pos + clen, cp2);
                if (unicode::is_L(cp2) || unicode::is_M(cp2)) {
                    branch2 = true;
                    p2 = pos + clen + l2;
                }
            }
        }
        if (!branch2 && is_lm) {
            branch2 = true;
            p2 = pos + clen;
        }
        if (branch2) {
            while (p2 < n) {
                uint32_t cnext = 0;
                size_t lnext = decode_utf8(s, n, p2, cnext);
                if (!unicode::is_L(cnext) && !unicode::is_M(cnext)) break;
                p2 += lnext;
            }
            pos = p2;
            out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
            continue;
        }

        // Branch 3: \p{N}
        if (unicode::is_N(cp)) {
            pos += clen;
            out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
            continue;
        }

        // Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
        bool branch4 = false;
        size_t p4 = pos;
        if (cp == ' ' && pos + 1 < n) {
            uint32_t cp2 = 0;
            size_t l2 = decode_utf8(s, n, pos + 1, cp2);
            if (is_non_space_non_lmn(cp2)) {
                branch4 = true;
                p4 = pos + 1 + l2;
            }
        } else if (is_non_space_non_lmn(cp)) {
            branch4 = true;
            p4 = pos + clen;
        }
        if (branch4) {
            while (p4 < n) {
                uint32_t cnext = 0;
                size_t lnext = decode_utf8(s, n, p4, cnext);
                if (!is_non_space_non_lmn(cnext)) break;
                p4 += lnext;
            }
            while (p4 < n && (s[p4] == '\r' || s[p4] == '\n')) {
                ++p4;
            }
            pos = p4;
            out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
            continue;
        }

        // Branches 5, 6, 7: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
        if (unicode::is_S(cp)) {
            size_t end_ws = pos;
            size_t prev_ws = pos;
            size_t last_nl_end = std::string::npos;
            while (end_ws < n) {
                uint32_t cnext = 0;
                size_t lnext = decode_utf8(s, n, end_ws, cnext);
                if (!unicode::is_S(cnext)) break;
                prev_ws = end_ws;
                end_ws += lnext;
                if (cnext == '\r' || cnext == '\n') {
                    last_nl_end = end_ws;
                }
            }
            if (last_nl_end != std::string::npos) {
                // Branch 5: \s*[\r\n]+
                pos = last_nl_end;
            } else if (end_ws == n) {
                // Branch 6 at EOF: \s+(?!\S) matches whole run
                pos = end_ws;
            } else if (prev_ws > pos) {
                // Branch 6 before \S: backtrack 1 whitespace char
                pos = prev_ws;
            } else {
                // Branch 7: single whitespace char before \S
                pos = end_ws;
            }
            out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
            continue;
        }

        // Fallback (unreachable for valid Unicode; guards against infinite loop)
        pos += clen;
        out.emplace_back(static_cast<uint32_t>(start), static_cast<uint32_t>(pos));
    }
}

// ============================================================================
// Exact tiktoken byte_pair_merge
// ============================================================================
void Qwen4Tokenizer::bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;

    // Fast path: whole piece already in vocab (~90% of pieces)
    int32_t direct = lookup_rank(data, len);
    if (direct >= 0) {
        out.push_back(direct);
        return;
    }

    if (len == 1) {
        // Every single byte 0..255 is in tiktoken.model; guard defensively
        int32_t r = lookup_rank(data, 1);
        if (r >= 0) out.push_back(r);
        return;
    }

    constexpr int32_t kMaxRank = std::numeric_limits<int32_t>::max();

    if (len <= 128) {
        // Stack-allocated tiktoken exact O(L^2) algorithm (zero heap allocs!)
        struct Part {
            uint32_t start;
            int32_t rank;
        };
        Part parts[129];
        size_t m = len + 1;
        int32_t min_rank = kMaxRank;
        size_t min_idx = 0;

        for (size_t i = 0; i < len - 1; ++i) {
            int32_t r = lookup_rank(data + i, 2);
            if (r < 0) r = kMaxRank;
            parts[i] = Part{static_cast<uint32_t>(i), r};
            if (r < min_rank) {
                min_rank = r;
                min_idx = i;
            }
        }
        parts[len - 1] = Part{static_cast<uint32_t>(len - 1), kMaxRank};
        parts[len] = Part{static_cast<uint32_t>(len), kMaxRank};

        auto get_pair_rank = [&](size_t idx) -> int32_t {
            if (idx + 3 >= m) return kMaxRank;
            uint32_t a = parts[idx].start;
            uint32_t b = parts[idx + 3].start;
            int32_t r = lookup_rank(data + a, b - a);
            return r >= 0 ? r : kMaxRank;
        };

        while (min_rank != kMaxRank) {
            const size_t i = min_idx;
            if (i > 0) {
                parts[i - 1].rank = get_pair_rank(i - 1);
            }
            parts[i].rank = get_pair_rank(i);
            // Remove parts[i + 1]
            std::memmove(&parts[i + 1], &parts[i + 2], (m - (i + 2)) * sizeof(Part));
            --m;

            min_rank = kMaxRank;
            min_idx = 0;
            for (size_t j = 0; j + 1 < m; ++j) {
                if (parts[j].rank < min_rank) {
                    min_rank = parts[j].rank;
                    min_idx = j;
                }
            }
        }

        for (size_t j = 0; j + 1 < m; ++j) {
            int32_t r = lookup_rank(data + parts[j].start, parts[j + 1].start - parts[j].start);
            if (r >= 0) out.push_back(r);
        }
        return;
    }

    // Large piece (len > 128): O(L log L) min-heap + doubly linked list with exact
    // (rank, left_byte_offset) tie-breaking matching tiktoken byte-for-byte.
    struct Node {
        int32_t prev;
        int32_t next;
        uint32_t end;
        bool alive;
    };
    std::vector<Node> nodes(len);
    for (size_t i = 0; i < len; ++i) {
        nodes[i] = Node{static_cast<int32_t>(i) - 1,
                        (i + 1 < len) ? static_cast<int32_t>(i + 1) : -1,
                        static_cast<uint32_t>(i + 1), true};
    }

    struct HeapItem {
        int32_t rank;
        uint32_t pos;
        uint32_t mid;
        uint32_t end_after_merge;
        bool operator>(const HeapItem& o) const {
            if (rank != o.rank) return rank > o.rank;
            return pos > o.pos;
        }
    };
    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    for (size_t i = 0; i + 1 < len; ++i) {
        int32_t r = lookup_rank(data + i, 2);
        if (r >= 0) {
            pq.push(HeapItem{r, static_cast<uint32_t>(i), static_cast<uint32_t>(i + 1),
                             static_cast<uint32_t>(i + 2)});
        }
    }

    while (!pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        const int32_t i = static_cast<int32_t>(top.pos);
        if (!nodes[i].alive || nodes[i].end != top.mid) continue;
        const int32_t j = nodes[i].next;
        if (j < 0 || !nodes[j].alive || nodes[j].end != top.end_after_merge) continue;

        // Merge j into i
        nodes[i].end = nodes[j].end;
        nodes[j].alive = false;
        const int32_t nxt = nodes[j].next;
        nodes[i].next = nxt;
        if (nxt >= 0) nodes[nxt].prev = i;

        // Update left neighbor (prev, i)
        const int32_t prv = nodes[i].prev;
        if (prv >= 0 && nodes[prv].alive) {
            int32_t r = lookup_rank(data + prv, nodes[i].end - static_cast<uint32_t>(prv));
            if (r >= 0) {
                pq.push(HeapItem{r, static_cast<uint32_t>(prv), nodes[prv].end, nodes[i].end});
            }
        }
        // Update right neighbor (i, nxt)
        if (nxt >= 0 && nodes[nxt].alive) {
            int32_t r = lookup_rank(data + i, nodes[nxt].end - static_cast<uint32_t>(i));
            if (r >= 0) {
                pq.push(HeapItem{r, static_cast<uint32_t>(i), nodes[i].end, nodes[nxt].end});
            }
        }
    }

    for (int32_t cur = 0; cur >= 0; cur = nodes[cur].next) {
        int32_t r = lookup_rank(data + cur, nodes[cur].end - static_cast<uint32_t>(cur));
        if (r >= 0) out.push_back(r);
    }
}

void Qwen4Tokenizer::encode_ordinary_into(std::string_view text, std::vector<int32_t>& out) const {
    if (text.empty()) return;

    std::vector<std::pair<uint32_t, uint32_t>> spans;
    pretokenize_spans(text, spans);
    if (spans.empty()) return;

    const size_t n_spans = spans.size();
#ifdef _OPENMP
    if (n_spans >= 2048) {
        int n_threads = std::min(omp_get_max_threads(), 12);
        if (n_threads > 1) {
            std::vector<std::vector<int32_t>> local(static_cast<size_t>(n_threads));
            #pragma omp parallel num_threads(n_threads)
            {
                int tid = omp_get_thread_num();
                size_t begin = (n_spans * static_cast<size_t>(tid)) / static_cast<size_t>(n_threads);
                size_t end = (n_spans * static_cast<size_t>(tid + 1)) / static_cast<size_t>(n_threads);
                auto& buf = local[static_cast<size_t>(tid)];
                buf.reserve((end - begin) * 2);
                for (size_t i = begin; i < end; ++i) {
                    const auto [a, b] = spans[i];
                    bpe_encode_piece(text.data() + a, b - a, buf);
                }
            }
            size_t add = 0;
            for (const auto& v : local) add += v.size();
            out.reserve(out.size() + add);
            for (const auto& v : local) {
                out.insert(out.end(), v.begin(), v.end());
            }
            return;
        }
    }
#endif

    out.reserve(out.size() + n_spans + (n_spans >> 2));
    for (const auto& [a, b] : spans) {
        bpe_encode_piece(text.data() + a, b - a, out);
    }
}

std::vector<int32_t> Qwen4Tokenizer::tokenize_segment(std::string_view text,
                                                      bool allow_special) const {
    std::vector<int32_t> out;
    if (text.empty()) return out;

    if (!allow_special || special_list_.empty()) {
        encode_ordinary_into(text, out);
        return out;
    }

    // Fast path: whole text is a single special token
    if (text.size() <= 64) {
        int32_t sid = special_token_id(text);
        if (sid >= 0) {
            out.push_back(sid);
            return out;
        }
    }

    // Scan left-to-right for special tokens (indexed by first byte, longest-first)
    size_t pos = 0;
    size_t chunk_start = 0;
    const size_t n = text.size();
    while (pos < n) {
        const auto& bucket = special_by_first_[static_cast<uint8_t>(text[pos])];
        int32_t matched_id = -1;
        size_t matched_len = 0;
        for (size_t idx : bucket) {
            const auto& sp = special_list_[idx];
            if (pos + sp.text.size() <= n &&
                std::memcmp(text.data() + pos, sp.text.data(), sp.text.size()) == 0) {
                matched_id = sp.id;
                matched_len = sp.text.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (pos > chunk_start) {
                encode_ordinary_into(text.substr(chunk_start, pos - chunk_start), out);
            }
            out.push_back(matched_id);
            pos += matched_len;
            chunk_start = pos;
        } else {
            ++pos;
        }
    }
    if (chunk_start < n) {
        encode_ordinary_into(text.substr(chunk_start, n - chunk_start), out);
    }
    return out;
}

}  // namespace pico_http
