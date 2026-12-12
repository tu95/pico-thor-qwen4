#pragma once

#include "../antiloop.hpp"
#include "vision_prep.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace pico_http {

struct GenRequest {
    std::string req_id;
    std::string api;   // "openai" | "anthropic" | "responses" | "completions"
    std::string path;  // e.g. "/v1/chat/completions"

    std::vector<int32_t> prompt_ids;
    std::vector<ProcessedImage> images;

    int32_t max_tokens = 4096;
    float temperature = 0.0f;
    float top_p = 0.95f;
    int32_t top_k = 20;
    uint64_t seed = 42;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    // Option 3 zero-precision-loss anti-loop guardrails (all OFF when T=0 unless explicitly set)
    float dry_multiplier = 0.0f;
    float dry_base = 1.75f;
    int32_t dry_allowed_length = 3;
    int32_t dry_penalty_last_n = 4096;
    int32_t reasoning_budget = 0;
    bool think_loop_guard = false;
    int32_t think_answer_reserve = 0;
    std::vector<int32_t> stop_token_ids = {TOK_IM_END, TOK_ENDOFTEXT};
};

struct GenEndStats {
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t completion_tokens = 0;
    int32_t verify_steps = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "stop";  // "stop" | "length" | "cancelled" | "error"
    int32_t slot_id = 0;
    std::string error_msg;
    std::string think_loop_trigger;
    int32_t think_tokens_forced_at = 0;
};

// Lock-light per-request token channel between GPU engine worker thread and HTTP handler thread.
class GenStream {
public:
    enum class PopResult { TOKEN, END, TIMEOUT };

    bool push_token(int32_t tok) {
        if (cancelled_.load(std::memory_order_acquire)) return false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (cancelled_.load(std::memory_order_relaxed)) return false;
            tokens_.push_back(tok);
        }
        cv_.notify_one();
        return true;
    }

    void finish(GenEndStats stats) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            end_stats_ = std::move(stats);
            done_ = true;
        }
        cv_.notify_all();
    }

    void cancel() {
        cancelled_.store(true, std::memory_order_release);
        cv_.notify_all();
    }

    bool is_cancelled() const {
        return cancelled_.load(std::memory_order_acquire);
    }

    PopResult try_pop(int32_t& out_tok, GenEndStats& out_end) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!tokens_.empty()) {
            out_tok = tokens_.front();
            tokens_.pop_front();
            return PopResult::TOKEN;
        }
        if (done_) {
            out_end = end_stats_;
            return PopResult::END;
        }
        if (cancelled_.load(std::memory_order_relaxed)) {
            out_end = GenEndStats{};
            out_end.finish_reason = "cancelled";
            return PopResult::END;
        }
        return PopResult::TIMEOUT;
    }

    PopResult pop(int32_t& out_tok, GenEndStats& out_end, int timeout_ms) {
        std::unique_lock<std::mutex> lk(mu_);
        auto ready = [&]() { return !tokens_.empty() || done_ || cancelled_.load(std::memory_order_relaxed); };
        if (timeout_ms > 0) {
            if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), ready)) {
                return PopResult::TIMEOUT;
            }
        } else {
            cv_.wait(lk, ready);
        }
        if (!tokens_.empty()) {
            out_tok = tokens_.front();
            tokens_.pop_front();
            return PopResult::TOKEN;
        }
        if (done_) {
            out_end = end_stats_;
            return PopResult::END;
        }
        // Cancelled before engine finished
        out_end = GenEndStats{};
        out_end.finish_reason = "cancelled";
        return PopResult::END;
    }

private:
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<int32_t> tokens_;
    GenEndStats end_stats_;
    bool done_ = false;
    std::atomic<bool> cancelled_{false};
};

struct EngineInfo {
    std::string model_dir;
    std::string alias = "qwen4-35b-a3b";
    std::string version = "0.8.0-cpp";
    std::string commit;
    int32_t max_slots = 4;
    int32_t max_context = 262144;
    bool enable_dflash = true;
    bool enable_vision = true;
    bool has_lora = false;
    std::string kv_dtype = "fp8";
    std::string dense_dtype = "bf16";
    int32_t num_layers = 40;
    int32_t expert_total = 0;  // 256 experts x 40 MoE layers = 10240 (all resident in VRAM)
    std::string gpu_name = "NVIDIA Thor";
    std::string cuda_version = "13.2";
    std::string driver_version;
};

struct SlotLiveSnapshot {
    int32_t id = 0;
    bool is_processing = false;
    std::string state = "idle";  // "idle" | "prefill" | "decode"
    std::string api;
    std::string path;
    int32_t prompt_tokens = 0;
    int32_t reused = 0;
    int32_t prefill_done = 0;
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    int32_t n_ctx = 262144;
    double started = 0.0;      // unix epoch seconds
    double ttft_s = -1.0;      // <0 if not yet received first token
    double prompt_ms = -1.0;
    double tok_s = 0.0;        // live decode tok/s
    double draft_len = 0.0;    // EMA tokens/step or draft window
    int64_t drafts_offered = 0;
    int64_t drafts_accepted = 0;
    int32_t verify_steps = 0;
};

struct QueuedSnapshot {
    std::string api;
    std::string path;
    int32_t prompt_tokens = 0;
    double waited_s = 0.0;
};

struct EngineTelemetry {
    std::vector<SlotLiveSnapshot> slots;
    std::vector<QueuedSnapshot> queue;
    std::string live_state = "idle";  // "idle" | "reading" | "generating"
    double live_tok_s = 0.0;
    double live_prefill_tok_s = 0.0;
    double gpu_util_pct = 0.0;
    uint64_t gpu_mem_used = 0;
    uint64_t gpu_mem_total = 0;
    uint64_t gpu_vram_kv = 0;
    uint64_t gpu_vram_experts = 0;
};

class EngineRunner {
public:
    virtual ~EngineRunner() = default;
    virtual EngineInfo info() const = 0;
    virtual bool is_alive() const = 0;
    virtual void submit(GenRequest req, std::shared_ptr<GenStream> stream) = 0;
    virtual void begin_prep() {}
    virtual void end_prep() {}
    virtual void flush_cache() = 0;
    virtual EngineTelemetry telemetry() const = 0;
    virtual void set_token_class_table(const pico::TokenClassTable*) {}
};

}  // namespace pico_http
