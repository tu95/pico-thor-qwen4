#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pico_http {

// Canonical Qwen4 control token IDs (verified from tokenizer_config.json)
constexpr int32_t TOK_ENDOFTEXT     = 248044;
constexpr int32_t TOK_IM_START      = 248045;
constexpr int32_t TOK_IM_END        = 248046;
constexpr int32_t TOK_VISION_START  = 248053;
constexpr int32_t TOK_VISION_END    = 248054;
constexpr int32_t TOK_IMAGE_PAD     = 248056;
constexpr int32_t TOK_VIDEO_PAD     = 248057;
constexpr int32_t TOK_TOOL_CALL_O   = 248058;
constexpr int32_t TOK_TOOL_CALL_C   = 248059;
constexpr int32_t TOK_TOOL_RESP_O   = 248066;
constexpr int32_t TOK_TOOL_RESP_C   = 248067;
constexpr int32_t TOK_THINK_O       = 248068;
constexpr int32_t TOK_THINK_C       = 248069;

// Incremental UTF-8 decoder: buffers incomplete trailing multi-byte UTF-8 sequences
// across streamed tokens so clients never see broken U+FFFD splits mid-character.
class IncrementalUTF8Decoder {
public:
    std::string feed(std::string_view bytes);
    std::string flush();
    void reset() { buf_.clear(); }

private:
    std::string buf_;
};

// Pure C++20 Qwen4 byte-level BPE tokenizer matching tiktoken + Qwen4Tokenizer
// 100% token-for-token with OpenMP parallelism for large prompts.
class Qwen4Tokenizer {
public:
    Qwen4Tokenizer() = default;

    // Load tiktoken.model and tokenizer_config.json from model_dir.
    // Throws std::runtime_error on I/O or format errors.
    void load(const std::string& model_dir);

    // Core Qwen4 TokenizerProtocol method:
    //   allow_special=false -> ordinary text (special-looking substrings stay literal)
    //   allow_special=true  -> recognize all special tokens from tokenizer_config.json
    std::vector<int32_t> tokenize_segment(std::string_view text, bool allow_special = false) const;

    std::vector<int32_t> encode(std::string_view text, bool allow_special = false) const {
        return tokenize_segment(text, allow_special);
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        return decode_span(ids.data(), ids.size(), skip_special);
    }

    std::string decode_span(const int32_t* ids, size_t n, bool skip_special = false) const;

    // Raw bytes of a single token (empty view if out of range).
    std::string_view decode_token_bytes(int32_t id) const;

    bool is_special_id(int32_t id) const {
        return id >= 0 && static_cast<size_t>(id) < is_special_.size() && is_special_[static_cast<size_t>(id)] != 0;
    }

    int32_t special_token_id(std::string_view s) const;

    int32_t vocab_size() const { return static_cast<int32_t>(id_to_slice_.size()); }
    size_t num_merges() const { return num_merges_; }
    size_t num_specials() const { return special_list_.size(); }

    // Exposed for unit tests: run the exact 7-branch QWEN4_PAT_STR pre-tokenizer.
    static void pretokenize_spans(std::string_view text, std::vector<std::pair<uint32_t, uint32_t>>& out);

private:
    struct HashEntry {
        uint32_t offset = 0;
        uint16_t len = 0;
        uint16_t used = 0;
        int32_t rank = -1;
    };

    struct Slice {
        uint32_t offset = 0;
        uint32_t len = 0;
    };

    struct SpecialEntry {
        std::string text;
        int32_t id = -1;
    };

    static uint64_t hash_bytes(const char* data, size_t len);
    int32_t lookup_rank(const char* data, size_t len) const;
    void insert_rank(uint32_t offset, uint16_t len, int32_t rank);
    void bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const;
    void encode_ordinary_into(std::string_view text, std::vector<int32_t>& out) const;

    std::vector<char> arena_;
    std::vector<HashEntry> table_;
    size_t table_mask_ = 0;
    size_t num_merges_ = 0;

    std::vector<Slice> id_to_slice_;
    std::vector<uint8_t> is_special_;

    // Special token matching: fast 256-entry first-byte index into special_by_first_.
    std::vector<SpecialEntry> special_list_;
    std::vector<std::vector<size_t>> special_by_first_;
    std::unordered_map<std::string, int32_t> special_map_;
};

}  // namespace pico_http
