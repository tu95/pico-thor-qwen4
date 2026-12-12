#include "pico_engine_runner.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace pico_http {

namespace {

double now_epoch_s() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::string format_cuda_ver(int v) {
    if (v <= 0) return "";
    return std::to_string(v / 1000) + "." + std::to_string((v % 1000) / 10);
}

}  // namespace

PicoEngineRunner::PicoEngineRunner(pico::Engine& eng, std::string alias)
    : eng_(eng) {
    const auto& cfg = eng_.config();
    info_.model_dir = cfg.target_dir;
    info_.alias = std::move(alias);
    info_.version = "0.7.0-cpp";
    info_.max_slots = cfg.max_slots;
    info_.max_context = cfg.max_context;
    info_.enable_dflash = cfg.enable_dflash && eng_.weights().dflash2.loaded;
    info_.enable_vision = cfg.enable_vision && eng_.weights().vision.loaded;
    info_.has_lora = !cfg.lora_dir.empty();
    info_.kv_dtype = (cfg.kv_dtype == pico::KvDType::BF16) ? "bf16" : "fp8";
    info_.dense_dtype = (cfg.dense_dtype == pico::DenseDType::FP8) ? "fp8" : "bf16";
    info_.num_layers = pico::kLayers;
    info_.expert_total = pico::kLayers * pico::kExperts;

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess) {
        info_.gpu_name = prop.name;
    }
    int rt_ver = 0, drv_ver = 0;
    if (cudaRuntimeGetVersion(&rt_ver) == cudaSuccess && rt_ver > 0) {
        info_.cuda_version = format_cuda_ver(rt_ver);
    }
    if (cudaDriverGetVersion(&drv_ver) == cudaSuccess && drv_ver > 0) {
        info_.driver_version = format_cuda_ver(drv_ver);
    }

    last_slot_snap_.resize(static_cast<size_t>(std::max(1, cfg.max_slots)));
    for (int i = 0; i < static_cast<int>(last_slot_snap_.size()); ++i) {
        last_slot_snap_[static_cast<size_t>(i)].id = i;
        last_slot_snap_[static_cast<size_t>(i)].n_ctx = cfg.max_context;
    }
    cached_tel_.slots = last_slot_snap_;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        cached_tel_.gpu_mem_total = static_cast<uint64_t>(total_b);
        cached_tel_.gpu_mem_used = (total_b > free_b) ? static_cast<uint64_t>(total_b - free_b) : 0;
    }
    // Qwen4-35B-A3B NVFP4 routed experts + shared experts (~18.2 GiB resident in VRAM)
    cached_tel_.gpu_vram_experts = 18200ULL * 1024 * 1024;
    // QSA KV + indexer pool across max_slots x max_context
    const uint64_t kv_bytes_per_tok = (cfg.kv_dtype == pico::KvDType::BF16) ? 21760ULL : 11520ULL;
    cached_tel_.gpu_vram_kv = static_cast<uint64_t>(cfg.max_slots) *
                              static_cast<uint64_t>(cfg.max_context) * kv_bytes_per_tok;
}

PicoEngineRunner::~PicoEngineRunner() {
    stop();
}

void PicoEngineRunner::start() {
    if (worker_.joinable()) return;
    stop_.store(false, std::memory_order_release);
    alive_.store(true, std::memory_order_release);
    worker_ = std::thread(&PicoEngineRunner::worker_loop, this);
}

void PicoEngineRunner::stop() {
    stop_.store(true, std::memory_order_release);
    alive_.store(false, std::memory_order_release);
    q_cv_.notify_all();
    if (worker_.joinable()) worker_.join();
}

void PicoEngineRunner::submit(GenRequest req, std::shared_ptr<GenStream> stream) {
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        queue_.push_back(PendingJob{std::move(req), std::move(stream), std::chrono::steady_clock::now()});
    }
    q_cv_.notify_one();
}

void PicoEngineRunner::begin_prep() {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        notify = (prep_inflight_ == 0 && !queue_.empty());
        ++prep_inflight_;
    }
    if (notify) q_cv_.notify_one();
}

void PicoEngineRunner::end_prep() {
    bool notify = false;
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        if (prep_inflight_ > 0) --prep_inflight_;
        notify = (prep_inflight_ == 0);
    }
    if (notify) q_cv_.notify_one();
}

void PicoEngineRunner::flush_cache() {
    std::unique_lock<std::mutex> lk(q_mu_);
    uint64_t target = flush_done_gen_ + 1;
    flush_requested_ = true;
    q_cv_.notify_one();
    q_cv_.wait(lk, [&]() { return flush_done_gen_ >= target || stop_.load(std::memory_order_acquire); });
}

EngineTelemetry PicoEngineRunner::telemetry() const {
    std::lock_guard<std::mutex> lk(tel_mu_);
    EngineTelemetry out = cached_tel_;
    // Refresh queue snapshot under q_mu_
    std::lock_guard<std::mutex> qlk(q_mu_);
    out.queue.clear();
    auto now = std::chrono::steady_clock::now();
    for (const auto& pj : queue_) {
        QueuedSnapshot qs;
        qs.api = pj.req.api;
        qs.path = pj.req.path;
        qs.prompt_tokens = static_cast<int32_t>(pj.req.prompt_ids.size());
        qs.waited_s = std::chrono::duration<double>(now - pj.enqueued_at).count();
        out.queue.push_back(std::move(qs));
    }
    return out;
}

void PicoEngineRunner::refresh_telemetry_locked(
    const std::vector<std::unique_ptr<RunningJob>>& running,
    double gpu_busy_ratio) {
    std::lock_guard<std::mutex> lk(tel_mu_);

    // Mark all slots idle by default (retaining ctx_used & last draft stats)
    for (auto& sl : last_slot_snap_) {
        sl.is_processing = false;
        sl.state = "idle";
        sl.tok_s = 0.0;
    }

    int n_prefill = 0, n_decode = 0;
    double agg_dec_tps = 0.0;
    double agg_pf_tps = 0.0;
    auto now = std::chrono::steady_clock::now();

    for (const auto& rj : running) {
        int sid = rj->sess.slot_id;
        if (sid < 0 || static_cast<size_t>(sid) >= last_slot_snap_.size()) continue;
        auto& sl = last_slot_snap_[static_cast<size_t>(sid)];
        sl.is_processing = true;
        sl.api = rj->api;
        sl.path = rj->path;
        sl.prompt_tokens = static_cast<int32_t>(rj->sess.prompt_ids.size());
        sl.reused = rj->sess.stats.cached_tokens;
        sl.prefill_done = rj->sess.prefill_off;
        sl.generated = rj->sess.stats.completion_tokens;
        sl.max_tokens = rj->sess.params.max_tokens;
        sl.ctx_used = std::min(sl.n_ctx, std::max(sl.prefill_done, sl.prompt_tokens) + sl.generated);
        sl.started = rj->started_epoch;
        sl.ttft_s = rj->ttft_s;
        sl.verify_steps = rj->sess.stats.verify_steps;
        if (rj->sess.stats.verify_steps > 0 && rj->sess.stats.completion_tokens > 0) {
            sl.draft_len = static_cast<double>(rj->sess.stats.completion_tokens) /
                           static_cast<double>(rj->sess.stats.verify_steps);
            sl.drafts_offered = static_cast<int64_t>(rj->sess.stats.verify_steps) * 7;
            sl.drafts_accepted = std::max<int64_t>(
                0, static_cast<int64_t>(rj->sess.stats.completion_tokens) - rj->sess.stats.verify_steps);
        }

        if (rj->sess.phase == pico::Engine::ActiveSession::Phase::PREFILL) {
            sl.state = "prefill";
            ++n_prefill;
            double pf_s = std::chrono::duration<double>(now - rj->sess.t_pf0).count();
            sl.prompt_ms = pf_s * 1000.0;
            int computed = std::max(0, rj->sess.prefill_off - rj->sess.stats.cached_tokens);
            if (pf_s > 0.05 && computed > 0) {
                agg_pf_tps += static_cast<double>(computed) / pf_s;
            }
        } else if (rj->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) {
            sl.state = "decode";
            ++n_decode;
            sl.prompt_ms = rj->sess.stats.prefill_ms;
            double dec_s = std::chrono::duration<double>(now - rj->sess.t_dec0).count();
            if (dec_s > 0.05 && rj->sess.stats.completion_tokens > 1) {
                sl.tok_s = static_cast<double>(rj->sess.stats.completion_tokens - 1) / dec_s;
            } else {
                sl.tok_s = rj->live_tok_s;
            }
            agg_dec_tps += sl.tok_s;
        }
    }

    cached_tel_.slots = last_slot_snap_;
    if (n_decode > 0) {
        cached_tel_.live_state = "generating";
        cached_tel_.live_tok_s = agg_dec_tps;
        cached_tel_.live_prefill_tok_s = (n_prefill > 0) ? (agg_pf_tps / n_prefill) : 0.0;
    } else if (n_prefill > 0) {
        cached_tel_.live_state = "reading";
        cached_tel_.live_tok_s = 0.0;
        cached_tel_.live_prefill_tok_s = agg_pf_tps / n_prefill;
    } else {
        cached_tel_.live_state = "idle";
        cached_tel_.live_tok_s = 0.0;
        cached_tel_.live_prefill_tok_s = 0.0;
    }
    cached_tel_.gpu_util_pct = std::clamp(gpu_busy_ratio * 100.0, 0.0, 100.0);

    // Only query cudaMemGetInfo when completely idle so we never synchronize or
    // stall the async CUDA prefill/decode pipeline between chunks!
    if (running.empty()) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            cached_tel_.gpu_mem_total = static_cast<uint64_t>(total_b);
            cached_tel_.gpu_mem_used = (total_b > free_b) ? static_cast<uint64_t>(total_b - free_b) : 0;
        }
    }
}

void PicoEngineRunner::worker_loop() {
    std::vector<std::unique_ptr<RunningJob>> running;
    auto win_start = std::chrono::steady_clock::now();
    double win_busy_sec = 0.0;
    double last_gpu_busy_ratio = 0.0;

    auto update_busy = [&](double step_sec) {
        win_busy_sec += step_sec;
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - win_start).count();
        if (elapsed >= 0.5) {
            last_gpu_busy_ratio = std::clamp(win_busy_sec / elapsed, 0.0, 1.0);
            win_start = now;
            win_busy_sec = 0.0;
        }
    };

    auto sweep_cancels = [&]() {
        for (size_t i = 0; i < running.size(); ) {
            RunningJob& j = *running[i];
            if (j.stream->is_cancelled()) {
                eng_.cancel_session(j.sess);
                GenEndStats es;
                es.prompt_tokens = j.sess.stats.prompt_tokens;
                es.cached_tokens = j.sess.stats.cached_tokens;
                es.completion_tokens = j.sess.stats.completion_tokens;
                es.verify_steps = j.sess.stats.verify_steps;
                es.prefill_ms = j.sess.stats.prefill_ms;
                es.decode_ms = j.sess.stats.decode_ms;
                es.finish_reason = "cancelled";
                es.slot_id = j.sess.slot_id;
                j.stream->finish(std::move(es));
                eng_.free_slot(j.sess.slot_id);
                running.erase(running.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    };

    auto reap_done = [&]() {
        for (size_t i = 0; i < running.size(); ) {
            if (running[i]->sess.phase == pico::Engine::ActiveSession::Phase::DONE) {
                RunningJob& j = *running[i];
                GenEndStats es;
                es.prompt_tokens = j.sess.stats.prompt_tokens;
                es.cached_tokens = j.sess.stats.cached_tokens;
                es.completion_tokens = j.sess.stats.completion_tokens;
                es.verify_steps = j.sess.stats.verify_steps;
                es.prefill_ms = j.sess.stats.prefill_ms;
                es.decode_ms = j.sess.stats.decode_ms;
                es.finish_reason = j.stream->is_cancelled() ? "cancelled" : j.sess.stats.finish_reason;
                es.slot_id = j.sess.slot_id;
                es.think_loop_trigger = j.sess.stats.think_loop_trigger;
                es.think_tokens_forced_at = j.sess.stats.think_tokens_forced_at;
                j.stream->finish(std::move(es));
                eng_.free_slot(j.sess.slot_id);
                running.erase(running.begin() + static_cast<ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
    };

    while (!stop_.load(std::memory_order_acquire)) {
        // 1. Wait when completely idle, then pop any jobs we can admit into a local batch
        std::vector<PendingJob> to_admit;
        {
            std::unique_lock<std::mutex> lk(q_mu_);
            if (running.empty() && queue_.empty() && !flush_requested_) {
                update_busy(0.0);
                lk.unlock();
                refresh_telemetry_locked(running, last_gpu_busy_ratio);
                lk.lock();
                q_cv_.wait_for(lk, std::chrono::milliseconds(200), [&]() {
                    return !queue_.empty() || flush_requested_ || stop_.load(std::memory_order_acquire);
                });
            }
            if (stop_.load(std::memory_order_acquire)) break;

            // Drop already-cancelled queued jobs immediately
            while (!queue_.empty() && queue_.front().stream->is_cancelled()) {
                GenEndStats es;
                es.finish_reason = "cancelled";
                queue_.front().stream->finish(std::move(es));
                queue_.pop_front();
            }

            // Handle /flush_cache safely once all running jobs finish
            if (flush_requested_ && running.empty()) {
                eng_.clear_all_prefix_caches();
                {
                    std::lock_guard<std::mutex> tlk(tel_mu_);
                    for (auto& sl : last_slot_snap_) sl.ctx_used = 0;
                }
                flush_requested_ = false;
                flush_done_gen_ += 1;
                q_cv_.notify_all();
            }

            // Event-driven burst coalescer (Pillar 2.5D):
            // 1) When waking from completely idle (running.empty()), wait up to idle_coalesce_ms (4ms)
            //    so simultaneous TCP bursts arriving sequentially through cpp-httplib's acceptor enter begin_prep().
            // 2) Whenever sibling HTTP handlers are mid-parse/tokenize (prep_inflight_ > 0), wait up to
            //    coalesce_ms (12ms) until all siblings submit, packing 100% into ONE forward_target_varlen step!
            static const int idle_coalesce_ms = []() {
                const char* e = std::getenv("PICO_IDLE_COALESCE_MS");
                return (e && e[0]) ? std::max(0, std::atoi(e)) : 4;
            }();
            static const int coalesce_ms = []() {
                const char* e = std::getenv("PICO_COALESCE_MS");
                return (e && e[0]) ? std::max(0, std::atoi(e)) : 12;
            }();
            int avail_slots = eng_.config().max_slots - static_cast<int>(running.size());
            if (idle_coalesce_ms > 0 && running.empty() && !flush_requested_ && !queue_.empty() &&
                avail_slots > 1 && static_cast<int>(queue_.size()) < avail_slots && prep_inflight_ == 0) {
                auto idle_dl = std::chrono::steady_clock::now() + std::chrono::milliseconds(idle_coalesce_ms);
                q_cv_.wait_until(lk, idle_dl, [&]() {
                    return prep_inflight_ > 0 ||
                           static_cast<int>(queue_.size()) >= avail_slots ||
                           flush_requested_ ||
                           stop_.load(std::memory_order_acquire);
                });
                if (stop_.load(std::memory_order_acquire)) break;
            }
            if (coalesce_ms > 0 && !flush_requested_ && !queue_.empty() &&
                avail_slots > 0 && static_cast<int>(queue_.size()) < avail_slots && prep_inflight_ > 0) {
                auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(coalesce_ms);
                q_cv_.wait_until(lk, deadline, [&]() {
                    return prep_inflight_ == 0 ||
                           static_cast<int>(queue_.size()) >= avail_slots ||
                           flush_requested_ ||
                           stop_.load(std::memory_order_acquire);
                });
                if (stop_.load(std::memory_order_acquire)) break;
                // Drop any cancelled jobs that arrived during coalesce window
                while (!queue_.empty() && queue_.front().stream->is_cancelled()) {
                    GenEndStats es;
                    es.finish_reason = "cancelled";
                    queue_.front().stream->finish(std::move(es));
                    queue_.pop_front();
                }
            }

            while (!flush_requested_ && !queue_.empty() && avail_slots > 0) {
                to_admit.push_back(std::move(queue_.front()));
                queue_.pop_front();
                --avail_slots;
            }
        }

        // 2. Admit popped jobs outside q_mu_ so submit()/telemetry() never block on GPU ops
        for (size_t ai = 0; ai < to_admit.size(); ++ai) {
            auto& pj = to_admit[ai];
            if (pj.stream->is_cancelled()) {
                GenEndStats es;
                es.finish_reason = "cancelled";
                pj.stream->finish(std::move(es));
                continue;
            }

            std::vector<pico::VisionImageInput> vimgs;
            if (!pj.req.images.empty()) {
                if (!eng_.config().enable_vision || !eng_.weights().vision.loaded) {
                    GenEndStats es;
                    es.finish_reason = "error";
                    es.error_msg = "vision_disabled: server launched with --no-vision or vision weights missing";
                    pj.stream->finish(std::move(es));
                    continue;
                }
                vimgs.reserve(pj.req.images.size());
                for (auto& pi : pj.req.images) {
                    pico::VisionImageInput vi;
                    vi.token_offset = pi.token_offset;
                    vi.grid_t = pi.grid_t;
                    vi.grid_h = pi.grid_h;
                    vi.grid_w = pi.grid_w;
                    vi.content_hash = pi.content_hash;
                    vi.patches_bf16 = std::move(pi.patches_bf16);
                    vimgs.push_back(std::move(vi));
                }
            }

            int sid = eng_.alloc_slot_for_prompt(pj.req.prompt_ids, vimgs.empty() ? nullptr : &vimgs);
            if (sid < 0) {
                std::lock_guard<std::mutex> lk(q_mu_);
                for (size_t ri = to_admit.size(); ri > ai; --ri) {
                    queue_.push_front(std::move(to_admit[ri - 1]));
                }
                break;
            }

            auto job = std::make_unique<RunningJob>();
            job->req_id = std::move(pj.req.req_id);
            job->api = std::move(pj.req.api);
            job->path = std::move(pj.req.path);
            job->stream = std::move(pj.stream);
            job->started_epoch = now_epoch_s();
            job->t_start = std::chrono::steady_clock::now();
            job->last_dec_ts = job->t_start;

            job->sess.prompt_ids = std::move(pj.req.prompt_ids);
            job->sess.images = std::move(vimgs);
            job->sess.params.max_tokens = pj.req.max_tokens;
            job->sess.params.temperature = pj.req.temperature;
            job->sess.params.top_p = pj.req.top_p;
            job->sess.params.top_k = pj.req.top_k;
            job->sess.params.seed = pj.req.seed;
            job->sess.params.presence_penalty = pj.req.presence_penalty;
            job->sess.params.frequency_penalty = pj.req.frequency_penalty;
            job->sess.params.repetition_penalty = pj.req.repetition_penalty;
            job->sess.params.dry_multiplier = pj.req.dry_multiplier;
            job->sess.params.dry_base = pj.req.dry_base;
            job->sess.params.dry_allowed_length = pj.req.dry_allowed_length;
            job->sess.params.dry_penalty_last_n = pj.req.dry_penalty_last_n;
            job->sess.params.reasoning_budget = pj.req.reasoning_budget;
            job->sess.params.think_loop_guard = pj.req.think_loop_guard;
            job->sess.params.think_answer_reserve = pj.req.think_answer_reserve;
            job->sess.params.stop_token_ids = std::move(pj.req.stop_token_ids);

            RunningJob* raw_job = job.get();
            job->sess.on_token = [raw_job](int32_t tok) -> bool {
                if (!raw_job->has_first_tok) {
                    raw_job->has_first_tok = true;
                    raw_job->ttft_s = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - raw_job->t_start).count();
                }
                return raw_job->stream->push_token(tok);
            };

            eng_.start_session(job->sess, sid, /*allow_prefix_cache=*/true);
            running.push_back(std::move(job));
        }

        if (running.empty()) continue;

        sweep_cancels();
        if (running.empty()) {
            refresh_telemetry_locked(running, last_gpu_busy_ratio);
            continue;
        }

        // 3. Unified Variable-Length Packed Prefill + Decode (Pillar 2):
        //    Packs ALL pending prefills + ALL active decoders into ONE shared target forward!
        std::vector<pico::Engine::ActiveSession*> prefills, decs;
        prefills.reserve(running.size());
        decs.reserve(running.size());
        for (auto& j : running) {
            if (j->stream->is_cancelled()) continue;
            if (j->sess.phase == pico::Engine::ActiveSession::Phase::PREFILL)     prefills.push_back(&j->sess);
            else if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE) decs.push_back(&j->sess);
        }

        const bool had_decs = !decs.empty();
        auto t_step0 = std::chrono::steady_clock::now();
        const int pf_toks = eng_.step_mixed_batch(prefills, decs);
        update_busy(std::chrono::duration<double>(std::chrono::steady_clock::now() - t_step0).count());

        sweep_cancels();
        reap_done();

        // 4. Optional extra pure-decode smoothing ticks after large mixed prefill chunks (>= 1536 tok)
        static const int mixed_extra_dec = []() {
            const char* e = std::getenv("PICO_MIXED_EXTRA_DEC");
            return (e && e[0]) ? std::max(0, std::atoi(e)) : 1;
        }();
        static const int conc_dec_override = []() {
            const char* e = std::getenv("PICO_CONC_DEC_STEPS");
            return (e && e[0]) ? std::max(0, std::atoi(e)) : -1;
        }();
        const int extra_dec_steps = (pf_toks < 1200 || !had_decs) ? 0
            : (conc_dec_override >= 0 ? conc_dec_override : mixed_extra_dec);
        for (int ds = 0; ds < extra_dec_steps; ++ds) {
            sweep_cancels();
            std::vector<pico::Engine::ActiveSession*> dlist;
            dlist.reserve(running.size());
            for (auto& j : running) {
                if (j->sess.phase == pico::Engine::ActiveSession::Phase::DECODE && !j->stream->is_cancelled()) {
                    dlist.push_back(&j->sess);
                }
            }
            if (dlist.empty()) break;
            auto td0 = std::chrono::steady_clock::now();
            eng_.step_decode_batch(dlist);
            update_busy(std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count());
            reap_done();
        }

        refresh_telemetry_locked(running, last_gpu_busy_ratio);
    }

    // Clean shutdown: cancel any remaining running/queued jobs
    for (auto& j : running) {
        eng_.cancel_session(j->sess);
        GenEndStats es;
        es.finish_reason = "cancelled";
        j->stream->finish(std::move(es));
        eng_.free_slot(j->sess.slot_id);
    }
    running.clear();
    {
        std::lock_guard<std::mutex> lk(q_mu_);
        while (!queue_.empty()) {
            GenEndStats es;
            es.finish_reason = "cancelled";
            queue_.front().stream->finish(std::move(es));
            queue_.pop_front();
        }
        q_cv_.notify_all();
    }
}

}  // namespace pico_http
