#pragma once

#include "../engine.cuh"
#include "engine_bridge.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pico_http {

// Direct in-process EngineRunner backed by pico::Engine (zero Unix socket IPC).
class PicoEngineRunner final : public EngineRunner {
public:
    PicoEngineRunner(pico::Engine& eng, std::string alias);
    ~PicoEngineRunner() override;

    void start();
    void stop();

    EngineInfo info() const override { return info_; }
    bool is_alive() const override { return alive_.load(std::memory_order_acquire); }
    void submit(GenRequest req, std::shared_ptr<GenStream> stream) override;
    void begin_prep() override;
    void end_prep() override;
    void flush_cache() override;
    EngineTelemetry telemetry() const override;
    void set_token_class_table(const pico::TokenClassTable* tbl) override { eng_.set_token_class_table(tbl); }

private:
    struct PendingJob {
        GenRequest req;
        std::shared_ptr<GenStream> stream;
        std::chrono::steady_clock::time_point enqueued_at;
    };

    struct RunningJob {
        std::string req_id;
        std::string api;
        std::string path;
        std::shared_ptr<GenStream> stream;
        pico::Engine::ActiveSession sess;
        double started_epoch = 0.0;
        std::chrono::steady_clock::time_point t_start{};
        bool has_first_tok = false;
        double ttft_s = -1.0;
        std::chrono::steady_clock::time_point last_dec_ts{};
        int32_t last_dec_toks = 0;
        double live_tok_s = 0.0;
    };

    void worker_loop();
    void refresh_telemetry_locked(const std::vector<std::unique_ptr<RunningJob>>& running,
                                  double gpu_busy_ratio);

    pico::Engine& eng_;
    EngineInfo info_;
    std::atomic<bool> alive_{false};
    std::atomic<bool> stop_{false};
    std::thread worker_;

    mutable std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<PendingJob> queue_;
    int prep_inflight_ = 0;  // HTTP handlers currently JSON-parsing / tokenizing before submit()
    bool flush_requested_ = false;
    uint64_t flush_done_gen_ = 0;

    mutable std::mutex tel_mu_;
    EngineTelemetry cached_tel_;
    std::vector<SlotLiveSnapshot> last_slot_snap_;
};

}  // namespace pico_http
