#pragma once

#include "tokenizer.hpp"
#include "../../third_party/json.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace pico_http {

// Preserve JSON key insertion order (matching Python dict) so tool schemas and
// tool-call arguments serialize to byte-identical prompt tokens.
using ojson = nlohmann::ordered_json;

// Exact Python json.dumps(v, ensure_ascii=False) formatter (", " and ": " separators).
std::string py_json_dumps(const ojson& v);

// Unicode whitespace trimming matching Python str.lstrip/rstrip/strip.
std::string unicode_lstrip(std::string_view s);
std::string unicode_rstrip(std::string_view s);
std::string unicode_strip(std::string_view s);

struct EncodeSegment {
    std::string text;
    bool allow_special = false;
    bool trainable = false;
    std::string tag;
};

struct ChatEncodeOptions {
    bool add_generation_prompt = false;
    std::optional<bool> enable_thinking = std::nullopt;
    // "" (unset/null), "xhigh", "high", "low", "off"
    std::string reasoning_effort;
    bool preserve_thinking = true;
};

struct ParsedToolCall {
    std::string name;
    ojson arguments = ojson::object();  // ordered JSON object
};

struct ParsedAssistantOutput {
    std::optional<std::string> reasoning_content;
    std::optional<std::string> content;
    std::vector<ParsedToolCall> tool_calls;
};

// Exact C++20 port of Qwen4ChatEncoder from encoding_qwen4.py.
class Qwen4ChatEncoder {
public:
    explicit Qwen4ChatEncoder(const Qwen4Tokenizer& tok) : tok_(tok) {}

    bool strict_arguments = true;
    bool reorder_tool_results = true;

    // Validates (enable_thinking, reasoning_effort) and returns effective effort:
    // "xhigh" | "high" | "low" | "off". Throws std::invalid_argument on conflict.
    static std::string normalize_thinking_controls(
        std::optional<bool> enable_thinking,
        const std::string& reasoning_effort);

    // Resolve thinking controls from OpenAI / Anthropic / Responses request body + PICO_DEFAULT_EFFORT.
    static std::pair<std::optional<bool>, std::string> resolve_thinking_from_body(const ojson& body);

    ojson normalize_messages(const ojson& messages, bool preserve_thinking = true) const;

    std::vector<EncodeSegment> encode(
        const ojson& messages,
        const ojson& tools = ojson(),
        const ChatEncodeOptions& opts = {}) const;

    std::string render_string(
        const ojson& messages,
        const ojson& tools = ojson(),
        const ChatEncodeOptions& opts = {}) const;

    std::vector<int32_t> to_tokens(const std::vector<EncodeSegment>& segs) const;

    std::vector<int32_t> render_tokens(
        const ojson& messages,
        const ojson& tools = ojson(),
        const ChatEncodeOptions& opts = {}) const;

private:
    const Qwen4Tokenizer& tok_;

    static void add_sp(std::vector<EncodeSegment>& segs, std::string text,
                       const char* tag, bool trainable = false);
    static void add_dt(std::vector<EncodeSegment>& segs, std::string text,
                       const char* tag, bool trainable = false);

    ojson reorder_tool_results_impl(const ojson& messages) const;
    static ojson normalize_tools(const ojson& tools);
    std::vector<std::pair<std::string, ojson>> normalize_arguments(const ojson& arguments) const;
    static std::string as_text(const ojson& v);
    static std::string reasoning_to_text(const ojson& reasoning);

    void render_system(std::vector<EncodeSegment>& segs, const ojson& m,
                       const ojson* tools_norm) const;
    void render_user(std::vector<EncodeSegment>& segs, const ojson& m) const;
    void render_tool(std::vector<EncodeSegment>& segs, const ojson& m) const;
    void render_assistant(std::vector<EncodeSegment>& segs, const ojson& m) const;
    std::vector<EncodeSegment> tool_call_segments(const ojson& tc, bool trainable) const;
    void render_tools_block(std::vector<EncodeSegment>& segs, const ojson& tools_norm) const;
    void render_content(std::vector<EncodeSegment>& segs, const ojson& content,
                        const std::string& tag, bool trainable) const;
};

// Strict ID-delimited parser (exact port of parse_assistant_response_ids) with resilient
// fallback for truncated/malformed generations (exact match to server.py _safe_parse_assistant).
ParsedAssistantOutput parse_assistant_response_ids_strict(
    const std::vector<int32_t>& token_ids,
    const Qwen4Tokenizer& tok);

ParsedAssistantOutput safe_parse_assistant_output(
    const std::vector<int32_t>& token_ids,
    const Qwen4Tokenizer& tok);

// Parse a single <tool_call>...<function=...>...</function></tool_call> block (for streaming).
std::vector<ParsedToolCall> parse_tool_calls_from_text(std::string_view text);

// Protocol translators (OpenAI Chat / Anthropic Messages / OpenAI Responses)
bool is_image_part(const ojson& blk);
ojson to_openai_image_part(const ojson& blk);

// Normalize multimodal messages and extract ordered image specs.
// Throws std::invalid_argument if >32 images.
std::pair<ojson, std::vector<ojson>> normalize_multimodal_messages(const ojson& messages);

// Expand each TOK_IMAGE_PAD into merged_counts[i] copies; returns (expanded_ids, token_offsets).
std::pair<std::vector<int32_t>, std::vector<int32_t>> expand_image_pad_tokens(
    const std::vector<int32_t>& base_ids,
    const std::vector<int32_t>& merged_counts);

// Anthropic /v1/messages body -> (openai_messages, openai_tools)
std::pair<ojson, ojson> anthropic_to_openai_messages(const ojson& body);

// OpenAI /v1/responses body -> (openai_messages, openai_tools)
std::pair<ojson, ojson> responses_input_to_openai_messages(const ojson& body);

// Inject response_format (json_object / json_schema) constraint into messages.
ojson apply_response_format(const ojson& messages, const ojson& fmt);

// Apply tool_choice (none / auto / required / any / specific function) to messages & tools.
std::pair<ojson, ojson> apply_tool_choice(
    const ojson& messages,
    const ojson& tools,
    const ojson& tool_choice);

// Helper to generate short random hex IDs ("chatcmpl-...", "call_...", "toolu_...", etc.)
std::string random_hex(size_t n_hex_chars);

}  // namespace pico_http
