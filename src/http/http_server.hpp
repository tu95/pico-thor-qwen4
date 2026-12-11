#pragma once

#include "engine_bridge.hpp"
#include "metrics_store.hpp"
#include "qwen4_chat.hpp"
#include "tokenizer.hpp"

#include <atomic>
#include <memory>
#include <string>

namespace pico_http {

struct HttpServerConfig {
    std::string host = "0.0.0.0";
    int port = 8000;
    std::string model_dir;
    std::string alias = "qwen4-35b-a3b";
    std::string web_dir = "web";
    std::string api_key;
    int max_slots = 4;
    int max_context = 262144;
};

// Pure C++20 SGLang-parity HTTP/SSE server + Basalt Web UI (zero Python).
class PicoHttpServer {
public:
    PicoHttpServer(EngineRunner& runner, HttpServerConfig cfg);
    ~PicoHttpServer();

    PicoHttpServer(const PicoHttpServer&) = delete;
    PicoHttpServer& operator=(const PicoHttpServer&) = delete;

    // Blocking listen loop (returns 0 on clean stop, non-zero on bind failure).
    int run();

    // Non-blocking start (for unit tests) — binds and serves on a background thread.
    // Returns actual bound port (supports port=0), or -1 on error.
    int start_async();
    void stop();

    MetricsStore& metrics() { return metrics_; }
    const Qwen4Tokenizer& tokenizer() const { return tok_; }

private:
    struct Impl;

    EngineRunner& runner_;
    HttpServerConfig cfg_;
    Qwen4Tokenizer tok_;
    pico::TokenClassTable tok_class_tbl_;
    MetricsStore metrics_;
    std::atomic<bool> stopping_{false};
    std::unique_ptr<Impl> impl_;
};

}  // namespace pico_http
