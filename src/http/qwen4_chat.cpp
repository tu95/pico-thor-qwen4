#include "qwen4_chat.hpp"
#include "unicode_tables.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <unordered_map>

namespace pico_http {

namespace {

constexpr const char* kImStart      = "<|im_start|>";
constexpr const char* kImEnd        = "<|im_end|>";
constexpr const char* kToolCallO    = "<tool_call>";
constexpr const char* kToolCallC    = "</tool_call>";
constexpr const char* kThinkO       = "<think>";
constexpr const char* kThinkC       = "</think>";
constexpr const char* kVisionStart  = "<|vision_start|>";
constexpr const char* kVisionEnd    = "<|vision_end|>";
constexpr const char* kImagePad     = "<|image_pad|>";
constexpr const char* kVideoPad     = "<|video_pad|>";
constexpr const char* kAudioStart   = "<|audio_start|>";
constexpr const char* kAudioEnd     = "<|audio_end|>";
constexpr const char* kAudioPad     = "<|audio_pad|>";

constexpr size_t kMaxImagesPerReq = 32;

inline size_t decode_utf8_cp(const char* s, size_t n, size_t pos, uint32_t& cp) {
    uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) { cp = b0; return 1; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu);
            if (v >= 0x80u) { cp = v; return 2; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x0Fu) << 12) | ((b1 & 0x3Fu) << 6) | (b2 & 0x3Fu);
            if (v >= 0x800u && !(v >= 0xD800u && v <= 0xDFFFu)) { cp = v; return 3; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3 < n) {
        uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
        uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
        uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t v = ((b0 & 0x07u) << 18) | ((b1 & 0x3Fu) << 12) |
                         ((b2 & 0x3Fu) << 6) | (b3 & 0x3Fu);
            if (v >= 0x10000u && v <= 0x10FFFFu) { cp = v; return 4; }
        }
    }
    cp = 0xFFFDu;
    return 1;
}

// Python str.isspace() includes Unicode White_Space plus U+001C..U+001F.
inline bool is_py_space(uint32_t cp) {
    if (cp <= 0x20u) {
        return cp == ' ' || (cp >= 0x09u && cp <= 0x0Du) || (cp >= 0x1Cu && cp <= 0x1Fu);
    }
    return unicode::is_S(cp);
}

void dump_json_string(const std::string& s, std::string& out) {
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out.append(buf);
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    out.push_back('"');
}

void py_json_dumps_into(const ojson& v, std::string& out) {
    if (v.is_null()) {
        out.append("null");
    } else if (v.is_boolean()) {
        out.append(v.get<bool>() ? "true" : "false");
    } else if (v.is_number_integer()) {
        out.append(std::to_string(v.get<int64_t>()));
    } else if (v.is_number_unsigned()) {
        out.append(std::to_string(v.get<uint64_t>()));
    } else if (v.is_number_float()) {
        double d = v.get<double>();
        if (!std::isfinite(d)) {
            out.append("null");
        } else {
            // Use nlohmann's shortest round-trip double serializer (matches Python repr/json)
            out.append(v.dump());
        }
    } else if (v.is_string()) {
        dump_json_string(v.get_ref<const std::string&>(), out);
    } else if (v.is_array()) {
        out.push_back('[');
        bool first = true;
        for (const auto& elem : v) {
            if (!first) out.append(", ");
            first = false;
            py_json_dumps_into(elem, out);
        }
        out.push_back(']');
    } else if (v.is_object()) {
        out.push_back('{');
        bool first = true;
        for (auto it = v.begin(); it != v.end(); ++it) {
            if (!first) out.append(", ");
            first = false;
            dump_json_string(it.key(), out);
            out.append(": ");
            py_json_dumps_into(it.value(), out);
        }
        out.push_back('}');
    }
}

std::string normalize_effort_alias(std::string raw) {
    raw = unicode_strip(raw);
    std::string s;
    s.reserve(raw.size());
    for (char c : raw) {
        if (c == '-' || c == ' ') s.push_back('_');
        else s.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (s.empty()) return "";
    if (s == "off" || s == "none" || s == "disabled" || s == "false" || s == "0") return "off";
    if (s == "low" || s == "minimal" || s == "min") return "low";
    if (s == "high" || s == "medium" || s == "med" || s == "default" || s == "auto") return "high";
    if (s == "xhigh" || s == "x_high" || s == "extra_high" || s == "very_high" || s == "max") return "xhigh";
    return "";
}

std::string json_str_or_empty(const ojson& obj, const char* key) {
    auto it = obj.find(key);
    if (it == obj.end() || !it->is_string()) return "";
    return it->get<std::string>();
}

std::string json_stringify_scalar(const ojson& v) {
    if (v.is_string()) return v.get<std::string>();
    if (v.is_null()) return "";
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_float()) return v.dump();
    return py_json_dumps(v);
}

ojson parse_parameters_xml(std::string_view body) {
    ojson args = ojson::object();
    size_t pos = 0;
    const size_t n = body.size();
    while (pos < n) {
        // Match (?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>
        size_t tag = body.find("<parameter=", pos);
        if (tag == std::string_view::npos) break;
        // Verify tag is at start of body or preceded by \n
        if (tag > 0 && body[tag - 1] != '\n') {
            pos = tag + 11;
            continue;
        }
        size_t key_start = tag + 11;
        size_t gt = body.find('>', key_start);
        if (gt == std::string_view::npos) break;
        std::string key(body.substr(key_start, gt - key_start));

        size_t val_start = gt + 1;
        if (val_start < n && body[val_start] == '\r') ++val_start;
        if (val_start < n && body[val_start] == '\n') ++val_start;
        else {
            pos = gt + 1;
            continue;
        }

        // Find \r?\n</parameter>
        size_t search_from = val_start;
        size_t val_end = std::string_view::npos;
        size_t next_pos = std::string_view::npos;
        while (true) {
            size_t close_tag = body.find("</parameter>", search_from);
            if (close_tag == std::string_view::npos) break;
            if (close_tag > val_start && body[close_tag - 1] == '\n') {
                size_t ve = close_tag - 1;
                if (ve > val_start && body[ve - 1] == '\r') --ve;
                val_end = ve;
                next_pos = close_tag + 12;
                break;
            }
            if (close_tag == val_start) {
                // Empty value edge case (rare, requires preceding newline already consumed)
                search_from = close_tag + 12;
                continue;
            }
            search_from = close_tag + 1;
        }
        if (val_end == std::string_view::npos) {
            // Lenient fallback: look for </parameter> even without trailing newline
            size_t close_tag = body.find("</parameter>", val_start);
            if (close_tag == std::string_view::npos) break;
            val_end = close_tag;
            next_pos = close_tag + 12;
        }

        std::string val_str(body.substr(val_start, val_end - val_start));
        try {
            args[key] = ojson::parse(val_str);
        } catch (...) {
            args[key] = val_str;
        }
        pos = next_pos;
    }
    return args;
}

bool parse_single_toolcall_fullmatch(std::string_view inner, ParsedToolCall& out) {
    // Expects: \r?\n<function=NAME>\r?\nBODY</function>\r?\n
    size_t pos = 0;
    const size_t n = inner.size();
    if (pos < n && inner[pos] == '\r') ++pos;
    if (pos >= n || inner[pos] != '\n') return false;
    ++pos;

    constexpr std::string_view kFnOpen = "<function=";
    if (pos + kFnOpen.size() > n || inner.substr(pos, kFnOpen.size()) != kFnOpen) return false;
    pos += kFnOpen.size();

    size_t gt = inner.find('>', pos);
    if (gt == std::string_view::npos) return false;
    std::string name(inner.substr(pos, gt - pos));

    pos = gt + 1;
    if (pos < n && inner[pos] == '\r') ++pos;
    if (pos >= n || inner[pos] != '\n') return false;
    ++pos;

    // Tail must end with </function>\r?\n
    size_t end = n;
    if (end > pos && inner[end - 1] == '\n') --end;
    else return false;
    if (end > pos && inner[end - 1] == '\r') --end;

    constexpr std::string_view kFnClose = "</function>";
    if (end < pos + kFnClose.size() ||
        inner.substr(end - kFnClose.size(), kFnClose.size()) != kFnClose) {
        return false;
    }
    size_t body_end = end - kFnClose.size();
    std::string_view body = inner.substr(pos, body_end - pos);

    out.name = std::move(name);
    out.arguments = parse_parameters_xml(body);
    return true;
}

}  // namespace

// ============================================================================
// Utilities
// ============================================================================
std::string py_json_dumps(const ojson& v) {
    std::string out;
    out.reserve(64);
    py_json_dumps_into(v, out);
    return out;
}

std::string unicode_lstrip(std::string_view s) {
    size_t pos = 0;
    const size_t n = s.size();
    while (pos < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(s.data(), n, pos, cp);
        if (!is_py_space(cp)) break;
        pos += len;
    }
    return std::string(s.substr(pos));
}

std::string unicode_rstrip(std::string_view s) {
    // Walk forward remembering last non-space end (fast & handles multi-byte UTF-8 safely)
    size_t pos = 0;
    size_t last_non_ws_end = 0;
    const size_t n = s.size();
    while (pos < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(s.data(), n, pos, cp);
        pos += len;
        if (!is_py_space(cp)) {
            last_non_ws_end = pos;
        }
    }
    return std::string(s.substr(0, last_non_ws_end));
}

std::string unicode_strip(std::string_view s) {
    size_t pos = 0;
    const size_t n = s.size();
    while (pos < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(s.data(), n, pos, cp);
        if (!is_py_space(cp)) break;
        pos += len;
    }
    size_t start = pos;
    size_t last_non_ws_end = start;
    while (pos < n) {
        uint32_t cp = 0;
        size_t len = decode_utf8_cp(s.data(), n, pos, cp);
        pos += len;
        if (!is_py_space(cp)) {
            last_non_ws_end = pos;
        }
    }
    return std::string(s.substr(start, last_non_ws_end - start));
}

std::string random_hex(size_t n_hex_chars) {
    static constexpr char kHex[] = "0123456789abcdef";
    thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        return (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
    }());
    std::string out;
    out.reserve(n_hex_chars);
    uint64_t r = 0;
    for (size_t i = 0; i < n_hex_chars; ++i) {
        if ((i & 15u) == 0) r = rng();
        out.push_back(kHex[r & 0xFu]);
        r >>= 4;
    }
    return out;
}

// ============================================================================
// Qwen4ChatEncoder
// ============================================================================
std::string Qwen4ChatEncoder::normalize_thinking_controls(
    std::optional<bool> enable_thinking,
    const std::string& reasoning_effort) {
    if (!reasoning_effort.empty() &&
        reasoning_effort != "xhigh" && reasoning_effort != "high" &&
        reasoning_effort != "low" && reasoning_effort != "off") {
        throw std::invalid_argument("unsupported reasoning_effort value: " + reasoning_effort);
    }
    if (!enable_thinking.has_value()) {
        return reasoning_effort.empty() ? "high" : reasoning_effort;
    }
    if (!*enable_thinking) {
        if (reasoning_effort.empty() || reasoning_effort == "off") return "off";
        throw std::invalid_argument("conflict thinking settings: enable_thinking=false with reasoning_effort=" + reasoning_effort);
    }
    // *enable_thinking == true
    if (reasoning_effort == "off") {
        throw std::invalid_argument("conflict thinking settings: enable_thinking=true with reasoning_effort=off");
    }
    return reasoning_effort.empty() ? "high" : reasoning_effort;
}

std::pair<std::optional<bool>, std::string> Qwen4ChatEncoder::resolve_thinking_from_body(const ojson& body) {
    std::optional<bool> enable_thinking;
    if (body.contains("enable_thinking") && body["enable_thinking"].is_boolean()) {
        enable_thinking = body["enable_thinking"].get<bool>();
    }
    const ojson empty_obj = ojson::object();
    const ojson& chat_kw = (body.contains("chat_template_kwargs") && body["chat_template_kwargs"].is_object())
                               ? body["chat_template_kwargs"]
                               : empty_obj;
    if (!enable_thinking.has_value() && chat_kw.contains("enable_thinking") && chat_kw["enable_thinking"].is_boolean()) {
        enable_thinking = chat_kw["enable_thinking"].get<bool>();
    }

    const ojson& reasoning_obj = (body.contains("reasoning") && body["reasoning"].is_object())
                                     ? body["reasoning"] : empty_obj;
    const ojson& out_cfg = (body.contains("output_config") && body["output_config"].is_object())
                               ? body["output_config"] : empty_obj;
    const ojson& thinking_obj = (body.contains("thinking") && body["thinking"].is_object())
                                    ? body["thinking"] : empty_obj;

    auto first_nonempty = [&](const ojson& obj, const char* k) -> std::string {
        auto it = obj.find(k);
        if (it == obj.end() || it->is_null()) return "";
        if (it->is_string()) return it->get<std::string>();
        if (it->is_boolean()) return it->get<bool>() ? "true" : "false";
        return it->dump();
    };

    std::string raw_effort = first_nonempty(body, "reasoning_effort");
    if (raw_effort.empty()) raw_effort = first_nonempty(reasoning_obj, "effort");
    if (raw_effort.empty()) raw_effort = first_nonempty(chat_kw, "reasoning_effort");
    if (raw_effort.empty()) raw_effort = first_nonempty(out_cfg, "effort");
    if (raw_effort.empty()) raw_effort = first_nonempty(thinking_obj, "effort");

    std::string eff = normalize_effort_alias(raw_effort);

    if (!thinking_obj.empty()) {
        std::string tt = unicode_strip(json_str_or_empty(thinking_obj, "type"));
        std::transform(tt.begin(), tt.end(), tt.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (tt == "disabled") {
            eff = "off";
        } else if (tt == "enabled" || tt == "adaptive") {
            if (eff.empty()) {
                auto bt_it = thinking_obj.find("budget_tokens");
                if (bt_it != thinking_obj.end() && bt_it->is_number()) {
                    double bt = bt_it->get<double>();
                    if (bt <= 0.0) eff = "off";
                    else if (bt <= 4096.0) eff = "low";
                    else if (bt <= 16384.0) eff = "high";
                    else eff = "xhigh";
                } else {
                    enable_thinking = true;
                }
            }
        }
    }

    if (eff.empty() && !enable_thinking.has_value()) {
        const char* env_eff = std::getenv("PICO_DEFAULT_EFFORT");
        if (env_eff && *env_eff) {
            eff = normalize_effort_alias(env_eff);
        }
    }

    if (eff == "off") {
        return {false, "off"};
    }
    if (eff == "low" || eff == "high" || eff == "xhigh") {
        return {true, eff};
    }
    if (enable_thinking.has_value()) {
        return {enable_thinking, *enable_thinking ? "high" : "off"};
    }
    return {std::nullopt, ""};
}

void Qwen4ChatEncoder::add_sp(std::vector<EncodeSegment>& segs, std::string text,
                              const char* tag, bool trainable) {
    if (text.empty()) return;
    segs.push_back(EncodeSegment{std::move(text), true, trainable, tag});
}

void Qwen4ChatEncoder::add_dt(std::vector<EncodeSegment>& segs, std::string text,
                              const char* tag, bool trainable) {
    if (text.empty()) return;
    segs.push_back(EncodeSegment{std::move(text), false, trainable, tag});
}

std::string Qwen4ChatEncoder::as_text(const ojson& v) {
    if (v.is_string()) return v.get<std::string>();
    return py_json_dumps(v);
}

std::string Qwen4ChatEncoder::reasoning_to_text(const ojson& reasoning) {
    if (reasoning.is_null()) return "";
    if (reasoning.is_string()) return reasoning.get<std::string>();
    if (reasoning.is_array()) {
        std::string out;
        for (const auto& part : reasoning) {
            if (part.is_string()) {
                out.append(part.get_ref<const std::string&>());
            } else if (part.is_object()) {
                auto tp = part.find("type");
                if (tp == part.end() || tp->is_null() || (*tp == "text")) {
                    auto tx = part.find("text");
                    if (tx != part.end() && tx->is_string()) {
                        out.append(tx->get_ref<const std::string&>());
                    }
                } else {
                    out.append(as_text(part));
                }
            } else {
                out.append(as_text(part));
            }
        }
        return out;
    }
    return as_text(reasoning);
}

ojson Qwen4ChatEncoder::normalize_tools(const ojson& tools) {
    ojson out = ojson::array();
    if (!tools.is_array() || tools.empty()) return out;
    for (const auto& t : tools) {
        if (!t.is_object()) {
            throw std::invalid_argument("unsupported tool spec (expected object)");
        }
        if (t.contains("type") && t["type"] == "function" && t.contains("function")) {
            out.push_back(t);
        } else if (t.contains("function")) {
            ojson w = ojson::object();
            w["type"] = "function";
            w["function"] = t["function"];
            out.push_back(std::move(w));
        } else {
            ojson w = ojson::object();
            w["type"] = "function";
            w["function"] = t;
            out.push_back(std::move(w));
        }
    }
    return out;
}

ojson Qwen4ChatEncoder::reorder_tool_results_impl(const ojson& messages) const {
    ojson out = ojson::array();
    // id -> (1-based pos, function name or empty)
    std::unordered_map<std::string, std::pair<int, std::string>> id_index;
    const size_t n = messages.size();
    size_t i = 0;
    while (i < n) {
        const auto& m = messages[i];
        std::string role = json_str_or_empty(m, "role");
        if (role == "assistant") {
            id_index.clear();
            auto tc_it = m.find("tool_calls");
            if (tc_it != m.end() && tc_it->is_array()) {
                int position = 0;
                for (const auto& tc : *tc_it) {
                    ++position;
                    if (!tc.is_object()) continue;
                    auto cid_it = tc.find("id");
                    if (cid_it == tc.end() || cid_it->is_null()) continue;
                    std::string key = json_stringify_scalar(*cid_it);
                    if (id_index.count(key)) continue;
                    std::string fn_name;
                    auto fn_it = tc.find("function");
                    if (fn_it != tc.end() && fn_it->is_object()) {
                        fn_name = json_str_or_empty(*fn_it, "name");
                    } else {
                        fn_name = json_str_or_empty(tc, "name");
                    }
                    id_index.emplace(std::move(key), std::make_pair(position, std::move(fn_name)));
                }
            }
            out.push_back(m);
            ++i;
            continue;
        }
        if (role != "tool") {
            out.push_back(m);
            ++i;
            continue;
        }

        struct RunItem {
            int pos;
            size_t off;
            ojson msg;
            std::string name;
        };
        std::vector<RunItem> run;
        size_t off = 0;
        bool unresolved = false;
        while (i < n && json_str_or_empty(messages[i], "role") == "tool") {
            const auto& tm = messages[i];
            std::string cid;
            bool has_cid = false;
            if (auto it = tm.find("tool_call_id"); it != tm.end() && !it->is_null()) {
                cid = json_stringify_scalar(*it);
                has_cid = true;
            } else if (auto it2 = tm.find("id"); it2 != tm.end() && !it2->is_null()) {
                cid = json_stringify_scalar(*it2);
                has_cid = true;
            }
            auto found = has_cid ? id_index.find(cid) : id_index.end();
            if (found == id_index.end()) {
                unresolved = true;
                run.push_back(RunItem{0, off, tm, ""});
            } else {
                run.push_back(RunItem{found->second.first, off, tm, found->second.second});
            }
            ++off;
            ++i;
        }
        if (unresolved) {
            for (auto& it : run) out.push_back(std::move(it.msg));
        } else {
            std::sort(run.begin(), run.end(), [](const RunItem& a, const RunItem& b) {
                if (a.pos != b.pos) return a.pos < b.pos;
                return a.off < b.off;
            });
            for (auto& it : run) {
                if (!it.name.empty()) {
                    it.msg["tool"] = it.name;
                    if (it.msg.contains("name")) it.msg["name"] = it.name;
                }
                out.push_back(std::move(it.msg));
            }
        }
    }
    return out;
}

ojson Qwen4ChatEncoder::normalize_messages(const ojson& messages, bool preserve_thinking) const {
    if (!messages.is_array()) {
        throw std::invalid_argument("messages must be an array");
    }
    ojson msgs = messages;
    for (auto& m : msgs) {
        if (!m.is_object()) {
            throw std::invalid_argument("message entry must be an object");
        }
        std::string role = json_str_or_empty(m, "role");
        if (role == "developer") {
            m["role"] = "system";
            role = "system";
        }
        if (role != "system" && role != "user" && role != "assistant" && role != "tool") {
            throw std::invalid_argument("unsupported message role: " + role);
        }
        if (!m.contains("reasoning_content") && m.contains("reasoning")) {
            m["reasoning_content"] = m["reasoning"];
            m.erase("reasoning");
        }
    }

    if (!preserve_thinking) {
        int last_user = -1;
        for (int i = static_cast<int>(msgs.size()) - 1; i >= 0; --i) {
            if (json_str_or_empty(msgs[static_cast<size_t>(i)], "role") == "user") {
                last_user = i;
                break;
            }
        }
        for (int i = 0; i < last_user; ++i) {
            auto& m = msgs[static_cast<size_t>(i)];
            if (json_str_or_empty(m, "role") == "assistant") {
                m["reasoning_content"] = ojson::array();
            }
        }
    }

    if (reorder_tool_results) {
        msgs = reorder_tool_results_impl(msgs);
    }
    return msgs;
}

std::vector<std::pair<std::string, ojson>> Qwen4ChatEncoder::normalize_arguments(const ojson& arguments) const {
    std::vector<std::pair<std::string, ojson>> pairs;
    if (arguments.is_null()) return pairs;

    ojson parsed = arguments;
    if (arguments.is_string()) {
        std::string s = unicode_strip(arguments.get_ref<const std::string&>());
        if (s.empty()) return pairs;
        try {
            parsed = ojson::parse(s);
        } catch (...) {
            if (strict_arguments) {
                throw std::invalid_argument("tool arguments not valid JSON: " + s);
            }
            pairs.emplace_back("", arguments);
            return pairs;
        }
    }

    if (parsed.is_object()) {
        for (auto it = parsed.begin(); it != parsed.end(); ++it) {
            pairs.emplace_back(it.key(), it.value());
        }
        return pairs;
    }
    if (parsed.is_array()) {
        for (const auto& item : parsed) {
            if (item.is_object()) {
                for (auto it = item.begin(); it != item.end(); ++it) {
                    pairs.emplace_back(it.key(), it.value());
                }
            } else if (strict_arguments) {
                throw std::invalid_argument("list argument element must be object");
            }
        }
        return pairs;
    }
    if (strict_arguments) {
        throw std::invalid_argument("unsupported tool arguments type");
    }
    pairs.emplace_back("", parsed);
    return pairs;
}

std::vector<EncodeSegment> Qwen4ChatEncoder::tool_call_segments(const ojson& tc, bool trainable) const {
    std::string name;
    ojson arguments;
    auto fn_it = tc.find("function");
    if (fn_it != tc.end() && fn_it->is_object()) {
        name = json_str_or_empty(*fn_it, "name");
        auto arg_it = fn_it->find("arguments");
        if (arg_it != fn_it->end()) arguments = *arg_it;
    } else {
        name = json_str_or_empty(tc, "name");
        auto arg_it = tc.find("arguments");
        if (arg_it != tc.end()) arguments = *arg_it;
    }

    auto pairs = normalize_arguments(arguments);
    std::string body;
    body.reserve(64);
    body.append("<function=");
    body.append(name);
    body.append(">\n");
    for (const auto& [k, v] : pairs) {
        body.append("<parameter=");
        body.append(k);
        body.append(">\n");
        body.append(as_text(v));
        body.append("\n</parameter>\n");
    }
    body.append("</function>\n");

    return {
        EncodeSegment{std::string(kToolCallO) + "\n", true, trainable, "tc/open"},
        EncodeSegment{std::move(body), false, trainable, "tc/body"},
        EncodeSegment{std::string(kToolCallC), true, trainable, "tc/close"},
    };
}

void Qwen4ChatEncoder::render_tools_block(std::vector<EncodeSegment>& segs, const ojson& tools_norm) const {
    add_sp(segs,
           "# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n",
           "tools/prose");
    for (const auto& t : tools_norm) {
        add_dt(segs, py_json_dumps(t), "tools/schema");
        add_sp(segs, "\n", "tools/sep");
    }
    add_sp(segs,
           "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
           "tools/prose2");
    add_sp(segs, std::string(kToolCallO) + "\n", "tools/ex");
    add_dt(segs,
           "<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n",
           "tools/ex");
    add_sp(segs, kToolCallC, "tools/ex");
}

void Qwen4ChatEncoder::render_content(std::vector<EncodeSegment>& segs, const ojson& content,
                                      const std::string& tag, bool trainable) const {
    if (content.is_null()) return;
    if (content.is_string()) {
        add_dt(segs, content.get<std::string>(), tag.c_str(), trainable);
        return;
    }
    if (content.is_array()) {
        for (const auto& part : content) {
            if (part.is_string()) {
                add_dt(segs, part.get<std::string>(), tag.c_str(), trainable);
                continue;
            }
            if (!part.is_object()) {
                add_dt(segs, as_text(part), tag.c_str(), trainable);
                continue;
            }
            std::string ptype = json_str_or_empty(part, "type");
            if (ptype == "text" || ptype == "input_text" || ptype == "output_text") {
                add_dt(segs, json_str_or_empty(part, "text"), tag.c_str(), trainable);
            } else if (ptype == "image" || ptype == "image_url" || ptype == "input_image") {
                std::string img_tag = tag + "/image";
                add_sp(segs, std::string(kVisionStart) + kImagePad + kVisionEnd, img_tag.c_str(), false);
            } else if (ptype == "video" || ptype == "video_url") {
                std::string vid_tag = tag + "/video";
                add_sp(segs, std::string(kVisionStart) + kVideoPad + kVisionEnd, vid_tag.c_str(), false);
            } else if (ptype == "audio" || ptype == "audio_url") {
                std::string aud_tag = tag + "/audio";
                add_sp(segs, std::string(kAudioStart) + kAudioPad + kAudioEnd, aud_tag.c_str(), false);
            } else if (part.contains("text") && part["text"].is_string()) {
                add_dt(segs, part["text"].get<std::string>(), tag.c_str(), trainable);
            } else {
                throw std::invalid_argument("unsupported content part type: " + ptype);
            }
        }
        return;
    }
    add_dt(segs, as_text(content), tag.c_str(), trainable);
}

void Qwen4ChatEncoder::render_system(std::vector<EncodeSegment>& segs, const ojson& m,
                                     const ojson* tools_norm) const {
    add_sp(segs, std::string(kImStart) + "system\n", "sys/role");
    std::vector<EncodeSegment> content_segs;
    auto c_it = m.find("content");
    if (c_it != m.end()) {
        render_content(content_segs, *c_it, "sys/content", false);
    }
    bool has_text = false;
    for (const auto& s : content_segs) {
        if (!s.text.empty()) has_text = true;
    }
    segs.insert(segs.end(), content_segs.begin(), content_segs.end());
    if (tools_norm && !tools_norm->empty()) {
        if (has_text) {
            add_sp(segs, "\n\n", "sys/sep");
        }
        render_tools_block(segs, *tools_norm);
    }
    add_sp(segs, std::string(kImEnd) + "\n", "sys/role");
}

void Qwen4ChatEncoder::render_user(std::vector<EncodeSegment>& segs, const ojson& m) const {
    add_sp(segs, std::string(kImStart) + "user\n", "user/role");
    auto c_it = m.find("content");
    if (c_it != m.end()) {
        render_content(segs, *c_it, "user/content", false);
    }
    add_sp(segs, std::string(kImEnd) + "\n", "user/role");
}

void Qwen4ChatEncoder::render_tool(std::vector<EncodeSegment>& segs, const ojson& m) const {
    add_sp(segs, std::string(kImStart) + "tool\n", "tool/role");
    auto c_it = m.find("content");
    if (c_it != m.end()) {
        render_content(segs, *c_it, "tool/content", false);
    }
    add_sp(segs, std::string("\n") + kImEnd + "\n", "tool/role");
}

void Qwen4ChatEncoder::render_assistant(std::vector<EncodeSegment>& segs, const ojson& m) const {
    add_sp(segs, std::string(kImStart) + "assistant\n", "asst/role", false);

    std::vector<EncodeSegment> content_block;
    if (auto c_it = m.find("content"); c_it != m.end()) {
        render_content(content_block, *c_it, "asst/content", true);
    }

    // Canonicalize outer data-text boundaries (exact match to encoding_qwen4.py)
    for (auto& seg : content_block) {
        if (seg.text.empty()) continue;
        if (seg.allow_special) break;
        seg.text = unicode_lstrip(seg.text);
        if (!seg.text.empty()) break;
    }
    for (auto it = content_block.rbegin(); it != content_block.rend(); ++it) {
        if (it->text.empty()) continue;
        if (it->allow_special) break;
        it->text = unicode_rstrip(it->text);
        if (!it->text.empty()) break;
    }

    add_sp(segs, kThinkO, "asst/think", true);
    if (auto r_it = m.find("reasoning_content"); r_it != m.end()) {
        std::string rtxt = unicode_strip(reasoning_to_text(*r_it));
        add_dt(segs, std::move(rtxt), "asst/think", true);
    }
    add_sp(segs, kThinkC, "asst/think", true);

    for (auto& seg : content_block) {
        if (!seg.text.empty()) segs.push_back(std::move(seg));
    }

    if (auto tc_it = m.find("tool_calls"); tc_it != m.end() && tc_it->is_array()) {
        for (const auto& tc : *tc_it) {
            auto tsegs = tool_call_segments(tc, true);
            segs.insert(segs.end(), tsegs.begin(), tsegs.end());
        }
    }

    add_sp(segs, kImEnd, "asst/role", true);
    add_sp(segs, "\n", "asst/role", false);
}

std::vector<EncodeSegment> Qwen4ChatEncoder::encode(
    const ojson& messages,
    const ojson& tools,
    const ChatEncodeOptions& opts) const {
    const std::string eff = normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort);
    ojson msgs = normalize_messages(messages, opts.preserve_thinking);
    ojson tools_norm = normalize_tools(tools);

    // Prepend reasoning effort system message
    {
        ojson effort_msg = ojson::object();
        effort_msg["role"] = "system";
        effort_msg["content"] = "Reasoning effort is set to " + eff + ".";
        msgs.insert(msgs.begin(), std::move(effort_msg));
    }

    int tools_target = -1;
    if (!tools_norm.empty()) {
        if (!msgs.empty() && json_str_or_empty(msgs[0], "role") == "system") {
            tools_target = 0;
        } else {
            ojson sys_msg = ojson::object();
            sys_msg["role"] = "system";
            sys_msg["content"] = "";
            msgs.insert(msgs.begin(), std::move(sys_msg));
            tools_target = 0;
        }
    }

    std::vector<EncodeSegment> segs;
    segs.reserve(msgs.size() * 4 + 8);
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        std::string role = json_str_or_empty(m, "role");
        if (role == "system") {
            render_system(segs, m, (static_cast<int>(i) == tools_target) ? &tools_norm : nullptr);
        } else if (role == "user") {
            render_user(segs, m);
        } else if (role == "assistant") {
            render_assistant(segs, m);
        } else if (role == "tool") {
            render_tool(segs, m);
        } else {
            throw std::invalid_argument("unsupported message role: " + role);
        }
    }

    if (opts.add_generation_prompt) {
        add_sp(segs, std::string(kImStart) + "assistant\n", "gen", false);
        add_sp(segs, kThinkO, "gen", false);
        if (eff == "off") {
            add_sp(segs, kThinkC, "gen", false);
        }
    }
    return segs;
}

std::string Qwen4ChatEncoder::render_string(
    const ojson& messages,
    const ojson& tools,
    const ChatEncodeOptions& opts) const {
    auto segs = encode(messages, tools, opts);
    std::string out;
    size_t total = 0;
    for (const auto& s : segs) total += s.text.size();
    out.reserve(total);
    for (const auto& s : segs) out.append(s.text);
    return out;
}

std::vector<int32_t> Qwen4ChatEncoder::to_tokens(const std::vector<EncodeSegment>& segs) const {
    std::vector<int32_t> ids;
    for (const auto& s : segs) {
        auto piece = tok_.tokenize_segment(s.text, s.allow_special);
        ids.insert(ids.end(), piece.begin(), piece.end());
    }
    return ids;
}

std::vector<int32_t> Qwen4ChatEncoder::render_tokens(
    const ojson& messages,
    const ojson& tools,
    const ChatEncodeOptions& opts) const {
    return to_tokens(encode(messages, tools, opts));
}

// ============================================================================
// Assistant Output & Tool-Call Parsing
// ============================================================================
ParsedAssistantOutput parse_assistant_response_ids_strict(
    const std::vector<int32_t>& token_ids,
    const Qwen4Tokenizer& tok) {
    size_t end_pos = token_ids.size();
    for (size_t i = 0; i < token_ids.size(); ++i) {
        if (token_ids[i] == TOK_IM_END) {
            end_pos = i;
            break;
        }
    }

    auto decode_slice = [&](size_t a, size_t b) -> std::string {
        if (b <= a) return "";
        return tok.decode_span(token_ids.data() + a, b - a, false);
    };

    auto find_after = [&](int32_t target, size_t start) -> size_t {
        for (size_t i = start; i < end_pos; ++i) {
            if (token_ids[i] == target) return i;
        }
        return std::string::npos;
    };

    ParsedAssistantOutput result;
    size_t start = 0;
    if (end_pos > 0 && token_ids[0] == TOK_THINK_O) {
        size_t close = find_after(TOK_THINK_C, 1);
        if (close == std::string::npos) {
            throw std::invalid_argument("incomplete assistant block: missing </think> control ID");
        }
        result.reasoning_content = decode_slice(1, close);
        start = close + 1;
    }

    size_t first_tc = find_after(TOK_TOOL_CALL_O, start);
    if (first_tc == std::string::npos) first_tc = end_pos;
    std::string prefix = decode_slice(start, first_tc);
    if (!prefix.empty()) result.content = std::move(prefix);
    if (first_tc == end_pos) return result;

    size_t pos = first_tc;
    while (pos < end_pos) {
        size_t close = find_after(TOK_TOOL_CALL_C, pos + 1);
        if (close == std::string::npos) {
            throw std::invalid_argument("incomplete assistant block: missing </tool_call> control ID");
        }
        std::string inner = decode_slice(pos + 1, close);
        ParsedToolCall tc;
        if (!parse_single_toolcall_fullmatch(inner, tc)) {
            throw std::invalid_argument("invalid tool-call function/parameter markup");
        }
        result.tool_calls.push_back(std::move(tc));
        size_t next_tc = find_after(TOK_TOOL_CALL_O, close + 1);
        if (next_tc == std::string::npos) break;
        pos = next_tc;
    }
    return result;
}

std::vector<ParsedToolCall> parse_tool_calls_from_text(std::string_view text) {
    std::vector<ParsedToolCall> out;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t o = text.find(kToolCallO, pos);
        if (o == std::string_view::npos) break;
        size_t inner_start = o + std::char_traits<char>::length(kToolCallO);
        size_t c = text.find(kToolCallC, inner_start);
        if (c == std::string_view::npos) break;
        ParsedToolCall tc;
        if (parse_single_toolcall_fullmatch(text.substr(inner_start, c - inner_start), tc)) {
            out.push_back(std::move(tc));
        }
        pos = c + std::char_traits<char>::length(kToolCallC);
    }
    return out;
}

ParsedAssistantOutput safe_parse_assistant_output(
    const std::vector<int32_t>& token_ids,
    const Qwen4Tokenizer& tok) {
    try {
        return parse_assistant_response_ids_strict(token_ids, tok);
    } catch (...) {
        // Fallback when output was truncated mid-think or mid-tool-call, or had malformed XML.
        size_t end_pos = token_ids.size();
        for (size_t i = 0; i < token_ids.size(); ++i) {
            if (token_ids[i] == TOK_IM_END) {
                end_pos = i;
                break;
            }
        }
        auto decode_slice = [&](size_t a, size_t b) -> std::string {
            if (b <= a) return "";
            return tok.decode_span(token_ids.data() + a, b - a, false);
        };

        ParsedAssistantOutput out;
        size_t start = 0;
        if (end_pos > 0 && token_ids[0] == TOK_THINK_O) {
            size_t close = std::string::npos;
            for (size_t i = 1; i < end_pos; ++i) {
                if (token_ids[i] == TOK_THINK_C) { close = i; break; }
            }
            if (close != std::string::npos) {
                out.reasoning_content = decode_slice(1, close);
                start = close + 1;
            } else {
                // Truncated inside thinking block
                out.reasoning_content = decode_slice(1, end_pos);
                return out;
            }
        }

        // Extract any valid tool calls, keep everything else as plain content
        std::string plain;
        size_t i = start;
        while (i < end_pos) {
            if (token_ids[i] == TOK_TOOL_CALL_O) {
                size_t close = std::string::npos;
                for (size_t j = i + 1; j < end_pos; ++j) {
                    if (token_ids[j] == TOK_TOOL_CALL_C) { close = j; break; }
                }
                if (close != std::string::npos) {
                    std::string inner = decode_slice(i + 1, close);
                    ParsedToolCall tc;
                    if (parse_single_toolcall_fullmatch(inner, tc)) {
                        out.tool_calls.push_back(std::move(tc));
                        i = close + 1;
                        continue;
                    }
                    plain.append(decode_slice(i, close + 1));
                    i = close + 1;
                    continue;
                }
                plain.append(decode_slice(i, end_pos));
                break;
            }
            size_t next_tc = end_pos;
            for (size_t j = i; j < end_pos; ++j) {
                if (token_ids[j] == TOK_TOOL_CALL_O) { next_tc = j; break; }
            }
            plain.append(decode_slice(i, next_tc));
            i = next_tc;
        }
        if (!plain.empty()) out.content = std::move(plain);
        return out;
    }
}

// ============================================================================
// Multimodal & Protocol Translators
// ============================================================================
bool is_image_part(const ojson& blk) {
    if (!blk.is_object()) return false;
    std::string t = json_str_or_empty(blk, "type");
    return t == "image" || t == "image_url" || t == "input_image";
}

ojson to_openai_image_part(const ojson& blk) {
    std::string bt = json_str_or_empty(blk, "type");
    if (bt == "image_url") {
        auto iu = blk.find("image_url");
        if (iu != blk.end() && iu->is_object()) {
            return ojson{{"type", "image_url"}, {"image_url", *iu}};
        }
        if (iu != blk.end() && iu->is_string()) {
            ojson out_iu = ojson::object();
            out_iu["url"] = *iu;
            if (blk.contains("detail") && blk["detail"].is_string()) {
                out_iu["detail"] = blk["detail"];
            }
            return ojson{{"type", "image_url"}, {"image_url", std::move(out_iu)}};
        }
        return blk;
    }
    if (bt == "input_image") {
        ojson out_iu = ojson::object();
        if (blk.contains("image_url") && blk["image_url"].is_object()) {
            out_iu = blk["image_url"];
        } else if (blk.contains("image_url") && blk["image_url"].is_string()) {
            out_iu["url"] = blk["image_url"];
        } else if (blk.contains("url") && blk["url"].is_string()) {
            out_iu["url"] = blk["url"];
        } else {
            out_iu["url"] = "";
        }
        if (blk.contains("detail") && blk["detail"].is_string() && !out_iu.contains("detail")) {
            out_iu["detail"] = blk["detail"];
        }
        return ojson{{"type", "image_url"}, {"image_url", std::move(out_iu)}};
    }
    if (bt == "image") {
        auto src = blk.find("source");
        if (src != blk.end() && src->is_object()) {
            std::string stype = unicode_strip(json_str_or_empty(*src, "type"));
            std::transform(stype.begin(), stype.end(), stype.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (stype == "base64") {
                std::string mt = json_str_or_empty(*src, "media_type");
                if (mt.empty()) mt = "image/png";
                std::string data = json_str_or_empty(*src, "data");
                ojson out_iu = ojson::object();
                out_iu["url"] = "data:" + mt + ";base64," + data;
                if (blk.contains("detail") && blk["detail"].is_string()) {
                    out_iu["detail"] = blk["detail"];
                }
                return ojson{{"type", "image_url"}, {"image_url", std::move(out_iu)}};
            }
            if (stype == "url") {
                ojson out_iu = ojson::object();
                out_iu["url"] = json_str_or_empty(*src, "url");
                if (blk.contains("detail") && blk["detail"].is_string()) {
                    out_iu["detail"] = blk["detail"];
                }
                return ojson{{"type", "image_url"}, {"image_url", std::move(out_iu)}};
            }
        }
        ojson out_iu = ojson::object();
        for (const char* k : {"image", "url", "image_url"}) {
            if (auto it = blk.find(k); it != blk.end() && !it->is_null()) {
                if (it->is_object()) out_iu = *it;
                else out_iu["url"] = json_stringify_scalar(*it);
                break;
            }
        }
        if (blk.contains("detail") && blk["detail"].is_string() && !out_iu.contains("detail")) {
            out_iu["detail"] = blk["detail"];
        }
        return ojson{{"type", "image_url"}, {"image_url", std::move(out_iu)}};
    }
    return blk;
}

std::pair<ojson, std::vector<ojson>> normalize_multimodal_messages(const ojson& messages) {
    bool has_any = false;
    if (messages.is_array()) {
        for (const auto& m : messages) {
            if (!m.is_object()) continue;
            auto c = m.find("content");
            if (c != m.end() && c->is_array()) {
                for (const auto& p : *c) {
                    if (is_image_part(p)) { has_any = true; break; }
                }
            }
            if (has_any) break;
        }
    }
    if (!has_any) {
        return {messages, {}};
    }

    ojson norm_msgs = ojson::array();
    std::vector<ojson> image_specs;
    for (const auto& m : messages) {
        if (!m.is_object()) { norm_msgs.push_back(m); continue; }
        auto c = m.find("content");
        bool msg_has_img = false;
        if (c != m.end() && c->is_array()) {
            for (const auto& p : *c) {
                if (is_image_part(p)) { msg_has_img = true; break; }
            }
        }
        if (!msg_has_img) {
            norm_msgs.push_back(m);
            continue;
        }
        ojson norm_parts = ojson::array();
        for (const auto& blk : *c) {
            if (is_image_part(blk)) {
                ojson ip = to_openai_image_part(blk);
                image_specs.push_back(ip);
                norm_parts.push_back(std::move(ip));
            } else if (blk.is_object()) {
                std::string bt = json_str_or_empty(blk, "type");
                if (bt == "text" || bt == "input_text" || bt == "output_text" || blk.contains("text")) {
                    norm_parts.push_back(ojson{{"type", "text"}, {"text", json_str_or_empty(blk, "text")}});
                } else {
                    norm_parts.push_back(blk);
                }
            } else if (blk.is_string()) {
                norm_parts.push_back(ojson{{"type", "text"}, {"text", blk}});
            }
        }
        ojson nm = m;
        nm["content"] = std::move(norm_parts);
        norm_msgs.push_back(std::move(nm));
    }

    if (image_specs.size() > kMaxImagesPerReq) {
        throw std::invalid_argument("too many images in request (" + std::to_string(image_specs.size()) +
                                    " > max " + std::to_string(kMaxImagesPerReq) + ")");
    }
    return {std::move(norm_msgs), std::move(image_specs)};
}

std::pair<std::vector<int32_t>, std::vector<int32_t>> expand_image_pad_tokens(
    const std::vector<int32_t>& base_ids,
    const std::vector<int32_t>& merged_counts) {
    if (merged_counts.empty()) return {base_ids, {}};
    std::vector<int32_t> expanded;
    size_t extra = 0;
    for (int32_t c : merged_counts) extra += static_cast<size_t>(std::max(0, c));
    expanded.reserve(base_ids.size() + extra);
    std::vector<int32_t> offsets;
    offsets.reserve(merged_counts.size());

    size_t img_idx = 0;
    for (int32_t tid : base_ids) {
        if (tid == TOK_IMAGE_PAD) {
            if (img_idx >= merged_counts.size()) {
                throw std::invalid_argument("prompt contains more <|image_pad|> tokens than image inputs");
            }
            offsets.push_back(static_cast<int32_t>(expanded.size()));
            expanded.insert(expanded.end(), static_cast<size_t>(merged_counts[img_idx]), TOK_IMAGE_PAD);
            ++img_idx;
        } else {
            expanded.push_back(tid);
        }
    }
    if (img_idx != merged_counts.size()) {
        throw std::invalid_argument("image placeholder mismatch in prompt");
    }
    return {std::move(expanded), std::move(offsets)};
}

std::pair<ojson, ojson> anthropic_to_openai_messages(const ojson& body) {
    ojson msgs = ojson::array();

    if (auto sys_it = body.find("system"); sys_it != body.end() && !sys_it->is_null()) {
        if (sys_it->is_string() && !sys_it->get_ref<const std::string&>().empty()) {
            msgs.push_back(ojson{{"role", "system"}, {"content", *sys_it}});
        } else if (sys_it->is_array()) {
            std::string sys_txt;
            bool first = true;
            for (const auto& b : *sys_it) {
                if (b.is_object() && json_str_or_empty(b, "type") == "text") {
                    if (!first) sys_txt.push_back('\n');
                    first = false;
                    sys_txt.append(json_str_or_empty(b, "text"));
                }
            }
            if (!sys_txt.empty()) {
                msgs.push_back(ojson{{"role", "system"}, {"content", std::move(sys_txt)}});
            }
        }
    }

    if (auto m_it = body.find("messages"); m_it != body.end() && m_it->is_array()) {
        for (const auto& m : *m_it) {
            if (!m.is_object()) continue;
            std::string role = json_str_or_empty(m, "role");
            if (role.empty()) role = "user";
            auto c_it = m.find("content");
            if (c_it == m.end() || c_it->is_null()) {
                msgs.push_back(ojson{{"role", role}, {"content", ""}});
                continue;
            }
            if (c_it->is_string()) {
                msgs.push_back(ojson{{"role", role}, {"content", *c_it}});
                continue;
            }
            if (!c_it->is_array()) {
                msgs.push_back(ojson{{"role", role}, {"content", json_stringify_scalar(*c_it)}});
                continue;
            }

            if (role == "assistant") {
                std::string texts;
                std::string thinks;
                ojson tcalls = ojson::array();
                for (const auto& blk : *c_it) {
                    if (!blk.is_object()) continue;
                    std::string bt = json_str_or_empty(blk, "type");
                    if (bt == "text") {
                        texts.append(json_str_or_empty(blk, "text"));
                    } else if (bt == "thinking") {
                        if (!thinks.empty()) thinks.push_back('\n');
                        thinks.append(json_str_or_empty(blk, "thinking"));
                    } else if (bt == "redacted_thinking") {
                        // Ignore opaque encrypted thinking blocks gracefully
                    } else if (bt == "tool_use") {
                        std::string tid = json_str_or_empty(blk, "id");
                        if (tid.empty()) tid = "call_" + random_hex(8);
                        ojson inp = (blk.contains("input") && !blk["input"].is_null())
                                        ? blk["input"] : ojson::object();
                        ojson fn = ojson::object();
                        fn["name"] = json_str_or_empty(blk, "name");
                        fn["arguments"] = py_json_dumps(inp);
                        ojson tc = ojson::object();
                        tc["id"] = std::move(tid);
                        tc["type"] = "function";
                        tc["function"] = std::move(fn);
                        tcalls.push_back(std::move(tc));
                    }
                }
                ojson entry = ojson::object();
                entry["role"] = "assistant";
                entry["content"] = std::move(texts);
                if (!thinks.empty()) entry["reasoning_content"] = std::move(thinks);
                if (!tcalls.empty()) entry["tool_calls"] = std::move(tcalls);
                msgs.push_back(std::move(entry));
            } else {
                // user turn: may contain tool_result, text, and/or image blocks
                ojson user_parts = ojson::array();
                bool user_has_img = false;
                for (const auto& blk : *c_it) {
                    if (!blk.is_object()) continue;
                    std::string bt = json_str_or_empty(blk, "type");
                    if (bt == "tool_result") {
                        std::string tuid = json_str_or_empty(blk, "tool_use_id");
                        auto rc_it = blk.find("content");
                        if (rc_it != blk.end() && rc_it->is_array()) {
                            bool rc_has_img = false;
                            for (const auto& x : *rc_it) {
                                if (is_image_part(x)) { rc_has_img = true; break; }
                            }
                            if (rc_has_img) {
                                ojson rc_parts = ojson::array();
                                for (const auto& x : *rc_it) {
                                    if (is_image_part(x)) {
                                        rc_parts.push_back(to_openai_image_part(x));
                                    } else if (x.is_object() && json_str_or_empty(x, "type") == "text") {
                                        rc_parts.push_back(ojson{{"type", "text"}, {"text", json_str_or_empty(x, "text")}});
                                    } else if (x.is_string()) {
                                        rc_parts.push_back(ojson{{"type", "text"}, {"text", x}});
                                    }
                                }
                                msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(tuid)}, {"content", std::move(rc_parts)}});
                            } else {
                                std::string rc_str;
                                bool first = true;
                                for (const auto& x : *rc_it) {
                                    if (x.is_object() && json_str_or_empty(x, "type") == "text") {
                                        if (!first) rc_str.push_back('\n');
                                        first = false;
                                        rc_str.append(json_str_or_empty(x, "text"));
                                    } else if (x.is_string()) {
                                        if (!first) rc_str.push_back('\n');
                                        first = false;
                                        rc_str.append(x.get_ref<const std::string&>());
                                    }
                                }
                                msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(tuid)}, {"content", std::move(rc_str)}});
                            }
                        } else {
                            std::string rc_str = (rc_it != blk.end()) ? json_stringify_scalar(*rc_it) : "";
                            msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(tuid)}, {"content", std::move(rc_str)}});
                        }
                    } else if (bt == "text") {
                        user_parts.push_back(ojson{{"type", "text"}, {"text", json_str_or_empty(blk, "text")}});
                    } else if (is_image_part(blk)) {
                        user_parts.push_back(to_openai_image_part(blk));
                        user_has_img = true;
                    }
                }
                if (!user_parts.empty()) {
                    if (user_has_img) {
                        msgs.push_back(ojson{{"role", "user"}, {"content", std::move(user_parts)}});
                    } else {
                        std::string joined;
                        for (const auto& p : user_parts) joined.append(json_str_or_empty(p, "text"));
                        msgs.push_back(ojson{{"role", "user"}, {"content", std::move(joined)}});
                    }
                }
            }
        }
    }

    ojson tools_out;
    if (auto t_it = body.find("tools"); t_it != body.end() && t_it->is_array() && !t_it->empty()) {
        tools_out = ojson::array();
        for (const auto& t : *t_it) {
            if (!t.is_object()) continue;
            ojson params = ojson{{"type", "object"}, {"properties", ojson::object()}};
            if (t.contains("input_schema") && t["input_schema"].is_object()) {
                params = t["input_schema"];
            } else if (t.contains("parameters") && t["parameters"].is_object()) {
                params = t["parameters"];
            }
            ojson fn = ojson::object();
            fn["name"] = json_str_or_empty(t, "name");
            fn["description"] = json_str_or_empty(t, "description");
            fn["parameters"] = std::move(params);
            tools_out.push_back(ojson{{"type", "function"}, {"function", std::move(fn)}});
        }
    }

    return {std::move(msgs), std::move(tools_out)};
}

std::pair<ojson, ojson> responses_input_to_openai_messages(const ojson& body) {
    ojson msgs = ojson::array();

    if (auto inst = body.find("instructions"); inst != body.end() && inst->is_string() &&
        !inst->get_ref<const std::string&>().empty()) {
        msgs.push_back(ojson{{"role", "system"}, {"content", *inst}});
    }

    auto inp_it = body.find("input");
    if (inp_it != body.end()) {
        if (inp_it->is_string()) {
            msgs.push_back(ojson{{"role", "user"}, {"content", *inp_it}});
        } else if (inp_it->is_array()) {
            for (const auto& item : *inp_it) {
                if (item.is_string()) {
                    msgs.push_back(ojson{{"role", "user"}, {"content", item}});
                    continue;
                }
                if (!item.is_object()) continue;
                std::string it = json_str_or_empty(item, "type");
                if (it == "function_call") {
                    std::string cid = json_str_or_empty(item, "call_id");
                    if (cid.empty()) cid = json_str_or_empty(item, "id");
                    if (cid.empty()) cid = "call_" + random_hex(8);
                    std::string args_s = "{}";
                    if (auto a_it = item.find("arguments"); a_it != item.end() && !a_it->is_null()) {
                        args_s = a_it->is_string() ? a_it->get<std::string>() : py_json_dumps(*a_it);
                    }
                    ojson tc = ojson::object();
                    tc["id"] = std::move(cid);
                    tc["type"] = "function";
                    tc["function"] = ojson{{"name", json_str_or_empty(item, "name")}, {"arguments", std::move(args_s)}};
                    // Merge consecutive function_call items into the preceding assistant turn if it has tool_calls
                    if (!msgs.empty() && json_str_or_empty(msgs.back(), "role") == "assistant" &&
                        msgs.back().contains("tool_calls") && msgs.back()["tool_calls"].is_array()) {
                        msgs.back()["tool_calls"].push_back(std::move(tc));
                    } else {
                        msgs.push_back(ojson{{"role", "assistant"}, {"content", ""}, {"tool_calls", ojson::array({std::move(tc)})}});
                    }
                } else if (it == "function_call_output") {
                    std::string cid = json_str_or_empty(item, "call_id");
                    auto o_it = item.find("output");
                    if (o_it != item.end() && o_it->is_array()) {
                        bool has_img = false;
                        for (const auto& x : *o_it) { if (is_image_part(x)) { has_img = true; break; } }
                        if (has_img) {
                            ojson parts = ojson::array();
                            for (const auto& x : *o_it) {
                                if (is_image_part(x)) parts.push_back(to_openai_image_part(x));
                                else if (x.is_object() && x.contains("text")) parts.push_back(ojson{{"type", "text"}, {"text", json_stringify_scalar(x["text"])}});
                                else if (x.is_string()) parts.push_back(ojson{{"type", "text"}, {"text", x}});
                            }
                            msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(cid)}, {"content", std::move(parts)}});
                        } else {
                            msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(cid)}, {"content", py_json_dumps(*o_it)}});
                        }
                    } else {
                        std::string out_s = (o_it != item.end()) ? json_stringify_scalar(*o_it) : "";
                        msgs.push_back(ojson{{"role", "tool"}, {"tool_call_id", std::move(cid)}, {"content", std::move(out_s)}});
                    }
                } else if (it == "reasoning") {
                    // Responses API reasoning item echoed back in multi-turn history
                    std::string rtxt;
                    if (auto sum = item.find("summary"); sum != item.end() && sum->is_array()) {
                        for (const auto& s : *sum) {
                            if (s.is_object() && s.contains("text") && s["text"].is_string()) {
                                if (!rtxt.empty()) rtxt.push_back('\n');
                                rtxt.append(s["text"].get_ref<const std::string&>());
                            }
                        }
                    }
                    if (!rtxt.empty()) {
                        msgs.push_back(ojson{{"role", "assistant"}, {"content", ""}, {"reasoning_content", std::move(rtxt)}});
                    }
                } else {
                    std::string role = json_str_or_empty(item, "role");
                    if (role.empty()) role = "user";
                    if (role == "developer") role = "system";
                    auto c_it = item.find("content");
                    if (c_it == item.end() || c_it->is_null()) {
                        msgs.push_back(ojson{{"role", std::move(role)}, {"content", ""}});
                    } else if (c_it->is_array()) {
                        bool has_img = false;
                        for (const auto& blk : *c_it) { if (is_image_part(blk)) { has_img = true; break; } }
                        if (has_img) {
                            ojson mm_parts = ojson::array();
                            for (const auto& blk : *c_it) {
                                if (is_image_part(blk)) mm_parts.push_back(to_openai_image_part(blk));
                                else if (blk.is_object()) {
                                    if (blk.contains("text")) mm_parts.push_back(ojson{{"type", "text"}, {"text", json_stringify_scalar(blk["text"])}});
                                    else if (blk.contains("content") && blk["content"].is_string()) mm_parts.push_back(ojson{{"type", "text"}, {"text", blk["content"]}});
                                } else if (blk.is_string()) {
                                    mm_parts.push_back(ojson{{"type", "text"}, {"text", blk}});
                                }
                            }
                            msgs.push_back(ojson{{"role", std::move(role)}, {"content", std::move(mm_parts)}});
                        } else {
                            std::string joined;
                            for (const auto& blk : *c_it) {
                                if (blk.is_object()) {
                                    if (blk.contains("text")) joined.append(json_stringify_scalar(blk["text"]));
                                    else if (blk.contains("content") && blk["content"].is_string()) joined.append(blk["content"].get_ref<const std::string&>());
                                } else if (blk.is_string()) {
                                    joined.append(blk.get_ref<const std::string&>());
                                }
                            }
                            msgs.push_back(ojson{{"role", std::move(role)}, {"content", std::move(joined)}});
                        }
                    } else {
                        msgs.push_back(ojson{{"role", std::move(role)}, {"content", json_stringify_scalar(*c_it)}});
                    }
                }
            }
        }
    }

    ojson tools_out;
    if (auto t_it = body.find("tools"); t_it != body.end() && t_it->is_array() && !t_it->empty()) {
        tools_out = ojson::array();
        for (const auto& t : *t_it) {
            if (!t.is_object()) continue;
            if (json_str_or_empty(t, "type") == "function" && t.contains("function")) {
                tools_out.push_back(t);
            } else if (t.contains("name")) {
                ojson params = (t.contains("parameters") && t["parameters"].is_object())
                                   ? t["parameters"]
                                   : ojson{{"type", "object"}, {"properties", ojson::object()}};
                ojson fn = ojson::object();
                fn["name"] = json_str_or_empty(t, "name");
                fn["description"] = json_str_or_empty(t, "description");
                fn["parameters"] = std::move(params);
                tools_out.push_back(ojson{{"type", "function"}, {"function", std::move(fn)}});
            }
        }
    }

    return {std::move(msgs), std::move(tools_out)};
}

ojson apply_response_format(const ojson& messages, const ojson& fmt) {
    if (!fmt.is_object()) return messages;
    std::string ftype = unicode_strip(json_str_or_empty(fmt, "type"));
    std::transform(ftype.begin(), ftype.end(), ftype.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    std::string hint;
    if (ftype == "json_object") {
        hint = "Respond strictly with a single valid JSON object and no surrounding markdown fences or extra commentary.";
    } else if (ftype == "json_schema") {
        const ojson& js = (fmt.contains("json_schema") && fmt["json_schema"].is_object()) ? fmt["json_schema"] : fmt;
        std::string schema_txt = "{}";
        if (js.contains("schema") && js["schema"].is_object()) {
            schema_txt = py_json_dumps(js["schema"]);
        }
        hint = "Respond strictly with a single valid JSON value matching this JSON Schema "
               "(no markdown fences or extra text): " + schema_txt;
    } else {
        return messages;
    }

    ojson out = messages.is_array() ? messages : ojson::array();
    if (!out.empty() && out[0].is_object() && json_str_or_empty(out[0], "role") == "system" &&
        out[0].contains("content") && out[0]["content"].is_string()) {
        std::string cur = out[0]["content"].get<std::string>();
        out[0]["content"] = cur.empty() ? hint : (cur + "\n\n" + hint);
    } else {
        out.insert(out.begin(), ojson{{"role", "system"}, {"content", std::move(hint)}});
    }
    return out;
}

std::pair<ojson, ojson> apply_tool_choice(
    const ojson& messages,
    const ojson& tools,
    const ojson& tool_choice) {
    if (tool_choice.is_null() || !tools.is_array() || tools.empty()) {
        return {messages, tools};
    }

    auto inject_hint = [&](const std::string& hint) -> ojson {
        ojson out = messages.is_array() ? messages : ojson::array();
        if (!out.empty() && out[0].is_object() && json_str_or_empty(out[0], "role") == "system" &&
            out[0].contains("content") && out[0]["content"].is_string()) {
            std::string cur = out[0]["content"].get<std::string>();
            out[0]["content"] = cur.empty() ? hint : (cur + "\n\n" + hint);
        } else {
            out.insert(out.begin(), ojson{{"role", "system"}, {"content", hint}});
        }
        return out;
    };

    if (tool_choice.is_string()) {
        std::string tc = unicode_strip(tool_choice.get<std::string>());
        if (tc == "none") {
            return {messages, ojson::array()};
        }
        if (tc == "required" || tc == "any") {
            return {inject_hint("You MUST call at least one of the provided functions to answer the user."), tools};
        }
        return {messages, tools};
    }
    if (tool_choice.is_object()) {
        std::string ttype = json_str_or_empty(tool_choice, "type");
        if (ttype == "none") {
            return {messages, ojson::array()};
        }
        if (ttype == "any" || ttype == "required") {
            return {inject_hint("You MUST call at least one of the provided functions to answer the user."), tools};
        }
        std::string target_name;
        if (ttype == "tool") {
            target_name = json_str_or_empty(tool_choice, "name");
        } else if (ttype == "function") {
            if (tool_choice.contains("function") && tool_choice["function"].is_object()) {
                target_name = json_str_or_empty(tool_choice["function"], "name");
            } else {
                target_name = json_str_or_empty(tool_choice, "name");
            }
        }
        if (!target_name.empty()) {
            return {inject_hint("You MUST call the function `" + target_name + "` to respond to the user."), tools};
        }
    }
    return {messages, tools};
}

}  // namespace pico_http
