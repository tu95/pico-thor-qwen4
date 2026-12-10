// Golden parity CLI helper: reads JSON test cases from stdin, writes JSON results to stdout.
// Compiled for unit testing C++ Qwen4Tokenizer + Qwen4ChatEncoder against Python tiktoken + encoding_qwen4.py.
#include "../src/http/qwen4_chat.hpp"
#include "../src/http/tokenizer.hpp"

#include <chrono>
#include <iostream>
#include <iterator>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: test_cpp_tokenizer <model_dir>\n";
        return 2;
    }
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    pico_http::Qwen4Tokenizer tok;
    tok.load(argv[1]);
    double load_ms = std::chrono::duration<double, std::milli>(clock::now() - t0).count();

    std::string input((std::istreambuf_iterator<char>(std::cin)),
                      std::istreambuf_iterator<char>());
    auto req = pico_http::ojson::parse(input);
    pico_http::ojson out = pico_http::ojson::object();
    out["load_ms"] = load_ms;
    out["num_merges"] = tok.num_merges();
    out["num_specials"] = tok.num_specials();

    pico_http::ojson seg_results = pico_http::ojson::array();
    for (const auto& item : req["segments"]) {
        std::string text = item["text"].get<std::string>();
        bool allow_special = item.value("allow_special", false);
        auto ts = clock::now();
        auto ids = tok.tokenize_segment(text, allow_special);
        double ms = std::chrono::duration<double, std::milli>(clock::now() - ts).count();
        std::string dec = tok.decode(ids);
        seg_results.push_back(pico_http::ojson{
            {"ids", ids},
            {"decoded", dec},
            {"ms", ms},
        });
    }
    out["segments"] = std::move(seg_results);

    pico_http::Qwen4ChatEncoder enc(tok);
    pico_http::ojson chat_results = pico_http::ojson::array();
    for (const auto& c : req["chats"]) {
        pico_http::ChatEncodeOptions opts;
        opts.add_generation_prompt = c.value("add_generation_prompt", true);
        if (c.contains("enable_thinking") && c["enable_thinking"].is_boolean()) {
            opts.enable_thinking = c["enable_thinking"].get<bool>();
        }
        if (c.contains("reasoning_effort") && c["reasoning_effort"].is_string()) {
            opts.reasoning_effort = c["reasoning_effort"].get<std::string>();
        }
        opts.preserve_thinking = c.value("preserve_thinking", true);
        pico_http::ojson tools = c.contains("tools") ? c["tools"] : pico_http::ojson();
        auto ids = enc.render_tokens(c["messages"], tools, opts);
        chat_results.push_back(pico_http::ojson{
            {"ids", ids},
            {"rendered", enc.render_string(c["messages"], tools, opts)},
        });
    }
    out["chats"] = std::move(chat_results);

    pico_http::ojson parse_results = pico_http::ojson::array();
    for (const auto& p : req["parses"]) {
        std::vector<int32_t> ids = p.get<std::vector<int32_t>>();
        auto r = pico_http::safe_parse_assistant_output(ids, tok);
        pico_http::ojson tcs = pico_http::ojson::array();
        for (const auto& tc : r.tool_calls) {
            tcs.push_back(pico_http::ojson{{"name", tc.name}, {"arguments", tc.arguments}});
        }
        parse_results.push_back(pico_http::ojson{
            {"reasoning_content", r.reasoning_content ? pico_http::ojson(*r.reasoning_content) : pico_http::ojson(nullptr)},
            {"content", r.content ? pico_http::ojson(*r.content) : pico_http::ojson(nullptr)},
            {"tool_calls", std::move(tcs)},
        });
    }
    out["parses"] = std::move(parse_results);

    std::cout << out.dump() << "\n";
    return 0;
}
