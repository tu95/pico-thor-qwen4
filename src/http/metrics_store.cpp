#include "metrics_store.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <sstream>

namespace pico_http {

namespace {

double now_epoch_sec() {
    using namespace std::chrono;
    return duration<double>(system_clock::now().time_since_epoch()).count();
}

std::string escape_prom_help(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') out.append("\\\\");
        else if (c == '\n') out.append("\\n");
        else out.push_back(c);
    }
    return out;
}

std::string escape_prom_label(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\\') out.append("\\\\");
        else if (c == '\n') out.append("\\n");
        else if (c == '"') out.append("\\\"");
        else out.push_back(c);
    }
    return out;
}

std::string fmt_f6(double v) {
    if (!std::isfinite(v)) return "0.000000";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.6f", v);
    return buf;
}

std::string fmt_le(double b) {
    if (b == std::floor(b)) {
        return std::to_string(static_cast<int64_t>(b));
    }
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%g", b);
    return buf;
}

std::string read_small_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) return "";
    std::string s;
    std::getline(f, s);
    return unicode_strip(s);
}

std::string collapse_line(std::string_view s, size_t limit = 240) {
    std::string out;
    out.reserve(std::min(s.size(), limit + 4));
    bool prev_ws = true;
    for (char c : s) {
        bool ws = (c == ' ' || c == '\t' || c == '\r' || c == '\n');
        if (ws) {
            if (!prev_ws) out.push_back(' ');
            prev_ws = true;
        } else {
            out.push_back(c);
            prev_ws = false;
        }
        if (out.size() > limit) break;
    }
    while (!out.empty() && out.back() == ' ') out.pop_back();
    if (out.size() > limit) {
        out.resize(limit - 1);
        while (!out.empty() && out.back() == ' ') out.pop_back();
        out.append("…");
    }
    return out;
}

std::string schema_type_str(const ojson& spec) {
    if (!spec.is_object()) return "";
    std::string kind;
    if (auto it = spec.find("type"); it != spec.end()) {
        if (it->is_string()) {
            kind = it->get<std::string>();
        } else if (it->is_array()) {
            for (const auto& k : *it) {
                if (!kind.empty()) kind.append(" | ");
                kind.append(k.is_string() ? k.get<std::string>() : k.dump());
            }
        }
    }
    if (kind.empty()) {
        const ojson* opts = nullptr;
        if (spec.contains("anyOf") && spec["anyOf"].is_array()) opts = &spec["anyOf"];
        else if (spec.contains("oneOf") && spec["oneOf"].is_array()) opts = &spec["oneOf"];
        if (opts) {
            for (const auto& o : *opts) {
                std::string t = schema_type_str(o);
                if (!t.empty()) {
                    if (!kind.empty()) kind.append(" | ");
                    kind.append(t);
                }
            }
        } else if (spec.contains("enum")) {
            kind = "enum";
        }
    }
    if (kind == "array" && spec.contains("items") && spec["items"].is_object()) {
        std::string itype = schema_type_str(spec["items"]);
        if (!itype.empty()) kind = "array of " + itype;
    }
    return kind;
}

}  // namespace

// ============================================================================
// Histogram
// ============================================================================
void MetricsStore::Histogram::observe(double v) {
    if (!std::isfinite(v)) return;
    if (v < 0.0) v = 0.0;
    auto it = std::lower_bound(buckets.begin(), buckets.end(), v);
    if (it != buckets.end()) {
        counts[static_cast<size_t>(it - buckets.begin())] += 1;
    }
    total_count += 1;
    total_sum += v;
}

void MetricsStore::Histogram::append_prometheus(
    std::string& out, const std::string& name, const std::string& help,
    const std::string& base_labels) const {
    out.append("# HELP ").append(name).append(" ").append(escape_prom_help(help)).append("\n");
    out.append("# TYPE ").append(name).append(" histogram\n");
    uint64_t running = 0;
    for (size_t i = 0; i < buckets.size(); ++i) {
        running += counts[i];
        out.append(name).append("_bucket{");
        if (!base_labels.empty()) out.append(base_labels).append(",");
        out.append("le=\"").append(fmt_le(buckets[i])).append("\"} ")
           .append(std::to_string(running)).append("\n");
    }
    out.append(name).append("_bucket{");
    if (!base_labels.empty()) out.append(base_labels).append(",");
    out.append("le=\"+Inf\"} ").append(std::to_string(total_count)).append("\n");
    out.append(name).append("_sum");
    if (!base_labels.empty()) out.append("{").append(base_labels).append("}");
    out.append(" ").append(fmt_f6(total_sum)).append("\n");
    out.append(name).append("_count");
    if (!base_labels.empty()) out.append("{").append(base_labels).append("}");
    out.append(" ").append(std::to_string(total_count)).append("\n");
}

// ============================================================================
// RequestTracker
// ============================================================================
RequestTracker::RequestTracker(MetricsStore& store, std::string endpoint, std::string api, bool stream)
    : store_(store),
      endpoint_(MetricsStore::normalize_endpoint(endpoint)),
      api_(std::move(api)),
      stream_(stream),
      t0_(std::chrono::steady_clock::now()) {}

RequestTracker::~RequestTracker() {
    on_engine_finish();
}

void RequestTracker::record_vision_preprocess(int32_t num_images, int32_t num_image_tokens, double duration_sec) {
    if (num_images <= 0) return;
    num_images_ = num_images;
    std::lock_guard<std::mutex> lk(store_.mu_);
    store_.vision_images_total_ += static_cast<uint64_t>(num_images);
    store_.vision_image_tokens_total_ += static_cast<uint64_t>(std::max(0, num_image_tokens));
    store_.vision_preprocess_seconds_.observe(std::max(0.0, duration_sec));
}

void RequestTracker::on_engine_start() {
    if (in_engine_) return;
    in_engine_ = true;
    phase_ = 1;
    {
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.requests_in_flight_ += 1;
        store_.requests_prefilling_ += 1;
    }
    store_.notify_state_changed();
}

void RequestTracker::on_token() {
    auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lk(store_.mu_);
    if (!has_first_token_) {
        has_first_token_ = true;
        first_token_ts_ = now;
        if (phase_ == 1) {
            store_.requests_prefilling_ = std::max<int64_t>(0, store_.requests_prefilling_ - 1);
            store_.requests_decoding_ += 1;
            phase_ = 2;
        }
    } else {
        double dt = std::chrono::duration<double>(now - prev_token_ts_).count();
        store_.itl_seconds_.observe(std::max(0.0, dt));
    }
    prev_token_ts_ = now;
    streamed_tokens_ += 1;
    store_.generation_tokens_total_ += 1;
}

void RequestTracker::on_engine_finish() {
    if (!in_engine_) return;
    in_engine_ = false;
    {
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.requests_in_flight_ = std::max<int64_t>(0, store_.requests_in_flight_ - 1);
        if (phase_ == 1) {
            store_.requests_prefilling_ = std::max<int64_t>(0, store_.requests_prefilling_ - 1);
        } else if (phase_ == 2) {
            store_.requests_decoding_ = std::max<int64_t>(0, store_.requests_decoding_ - 1);
        }
        phase_ = 0;
    }
    store_.notify_state_changed();
}

double RequestTracker::elapsed_sec() const {
    return std::max(0.0, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count());
}

double RequestTracker::ttft_sec() const {
    if (has_first_token_) {
        return std::max(0.0, std::chrono::duration<double>(first_token_ts_ - t0_).count());
    }
    return elapsed_sec();
}

void RequestTracker::record_complete(const GenEndStats& stats, int32_t prompt_len,
                                     const std::string& finish_reason, const std::string& req_id) {
    on_engine_finish();
    if (finalized_) return;
    finalized_ = true;

    const auto now = std::chrono::steady_clock::now();
    const double wall_s = std::max(0.0, std::chrono::duration<double>(now - t0_).count());
    const double ttft_s = has_first_token_
        ? std::max(0.0, std::chrono::duration<double>(first_token_ts_ - t0_).count())
        : wall_s;

    const int32_t p_toks = std::max(0, stats.prompt_tokens > 0 ? stats.prompt_tokens : prompt_len);
    const int32_t cached_toks = std::min(std::max(0, stats.cached_tokens), p_toks);
    const int32_t computed_toks = p_toks - cached_toks;
    const int32_t c_toks = std::max(0, stats.completion_tokens > 0 ? stats.completion_tokens : streamed_tokens_);
    const int32_t vsteps = std::max(0, stats.verify_steps);
    const double prefill_ms = std::max(0.0, stats.prefill_ms);
    const double decode_ms = std::max(0.0, stats.decode_ms);
    const double prefill_s = prefill_ms / 1000.0;
    const double decode_s = decode_ms / 1000.0;
    const std::string fin = MetricsStore::normalize_finish_reason(
        finish_reason.empty() ? stats.finish_reason : finish_reason);

    const double dec_tps = (decode_ms > 0.0 && c_toks > 0)
        ? (static_cast<double>(std::max(1, c_toks - 1)) / (decode_ms / 1000.0))
        : 0.0;
    const double now_ep = now_epoch_sec();

    {
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.requests_total_[{endpoint_, stream_ ? "true" : "false", "ok"}] += 1;
        store_.finish_reasons_[fin] += 1;

        store_.prompt_tokens_total_ += static_cast<uint64_t>(p_toks);
        store_.prompt_tokens_cached_total_ += static_cast<uint64_t>(cached_toks);
        store_.prompt_tokens_computed_total_ += static_cast<uint64_t>(computed_toks);

        if (c_toks > streamed_tokens_) {
            store_.generation_tokens_total_ += static_cast<uint64_t>(c_toks - streamed_tokens_);
        }
        store_.completed_generation_tokens_total_ += static_cast<uint64_t>(c_toks);
        store_.decode_verify_steps_total_ += static_cast<uint64_t>(vsteps);

        store_.prefill_kv_computed_tokens_sum_ += static_cast<uint64_t>(computed_toks);
        store_.prefill_kv_computed_tokens_count_ += 1;

        store_.ttft_seconds_.observe(ttft_s);
        store_.prefill_seconds_.observe(prefill_s);
        store_.decode_seconds_.observe(decode_s);
        store_.e2e_seconds_.observe(wall_s);

        if (num_images_ > 0) {
            store_.vision_requests_total_ += 1;
            store_.vision_prefill_seconds_.observe(prefill_s);
        }

        // Basalt Web UI totals & recent list
        store_.tot_requests_ += 1;
        store_.tot_written_ += static_cast<uint64_t>(c_toks);
        store_.tot_prompt_ += static_cast<uint64_t>(p_toks);
        store_.tot_reused_ += static_cast<uint64_t>(cached_toks);
        store_.tot_prompt_ms_ += prefill_ms;
        store_.tot_decode_ms_ += decode_ms;

        MetricsStore::RecentReq rr;
        rr.id = req_id;
        rr.time = now_ep;
        rr.api = api_;
        rr.path = endpoint_;
        rr.slot = stats.slot_id;
        rr.prompt_tokens = p_toks;
        rr.reused = cached_toks;
        rr.output_tokens = c_toks;
        rr.prompt_ms = prefill_ms;
        rr.decode_ms = decode_ms;
        rr.duration_s = wall_s;
        rr.ttft_s = ttft_s;
        rr.decode_tok_s = dec_tps;
        if (vsteps > 0 && c_toks > 0) {
            rr.draft_len = static_cast<double>(c_toks) / static_cast<double>(vsteps);
            rr.drafts_offered = static_cast<int64_t>(vsteps) * 7;
            rr.drafts_accepted = std::max<int64_t>(0, static_cast<int64_t>(c_toks) - vsteps);
        }
        store_.recent_reqs_.push_front(rr);
        if (store_.recent_reqs_.size() > 50) store_.recent_reqs_.pop_back();

        if (c_toks >= 8 && dec_tps > store_.best_decode_.tok_s) {
            store_.best_decode_ = MetricsStore::BestRecord{true, dec_tps, req_id, c_toks, now_ep};
        }
        if (computed_toks >= 512 && prefill_ms > 0.0) {
            double pf_tps = static_cast<double>(computed_toks) / (prefill_ms / 1000.0);
            if (pf_tps > store_.best_prefill_.tok_s) {
                store_.best_prefill_ = MetricsStore::BestRecord{true, pf_tps, req_id, computed_toks, now_ep};
            }
        }
    }
    store_.notify_state_changed();
}

void RequestTracker::record_cancelled() {
    on_engine_finish();
    if (finalized_) return;
    finalized_ = true;
    {
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.requests_total_[{endpoint_, stream_ ? "true" : "false", "cancelled"}] += 1;
    }
    store_.notify_state_changed();
}

void RequestTracker::record_error(const std::string& error_type) {
    on_engine_finish();
    if (finalized_) return;
    finalized_ = true;
    const std::string et = MetricsStore::normalize_error_type(error_type);
    {
        std::lock_guard<std::mutex> lk(store_.mu_);
        store_.requests_total_[{endpoint_, stream_ ? "true" : "false", "error"}] += 1;
        store_.errors_total_[{endpoint_, et}] += 1;
    }
    store_.notify_state_changed();
}

// ============================================================================
// MetricsStore
// ============================================================================
MetricsStore::MetricsStore(EngineInfo info, bool api_key_enabled)
    : info_(std::move(info)),
      api_key_enabled_(api_key_enabled),
      instance_id_(random_hex(12)),
      start_mono_(std::chrono::steady_clock::now()),
      start_epoch_(now_epoch_sec()),
      ttft_seconds_({0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0}),
      prefill_seconds_({0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0}),
      decode_seconds_({0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0}),
      e2e_seconds_({0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0, 300.0}),
      itl_seconds_({0.001, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5}),
      vision_preprocess_seconds_({0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0}),
      vision_prefill_seconds_({0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 120.0}),
      totals_since_(start_epoch_),
      hist_slot_tok_s_(static_cast<size_t>(std::max(1, info_.max_slots))) {
    const char* raw_vc = std::getenv("PICO_METRICS_VLLM_COMPAT");
    if (raw_vc && *raw_vc) {
        std::string s = unicode_strip(raw_vc);
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        vllm_compat_ = !(s == "0" || s == "false" || s == "no" || s == "off");
    }
    probe_static_hardware();
    last_sys_ = read_sys_sample();
}

MetricsStore::~MetricsStore() {
    stop_sampler();
}

void MetricsStore::probe_static_hardware() {
    // CPU name from /proc/cpuinfo
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line, part;
        int cores = 0;
        while (std::getline(f, line)) {
            if (line.rfind("processor", 0) == 0) ++cores;
            if (cpu_name_.empty() && line.rfind("model name", 0) == 0) {
                auto c = line.find(':');
                if (c != std::string::npos) cpu_name_ = unicode_strip(line.substr(c + 1));
            }
            if (part.empty() && line.rfind("CPU part", 0) == 0) {
                auto c = line.find(':');
                if (c != std::string::npos) part = unicode_strip(line.substr(c + 1));
            }
        }
        if (cpu_name_.empty()) {
            if (part == "0xd83" || part == "0xd82" || part == "0xd4f") {
                cpu_name_ = "ARM Neoverse V3AE (" + std::to_string(std::max(1, cores)) + "c)";
            } else {
                cpu_name_ = "ARM64 CPU (" + std::to_string(std::max(1, cores)) + "c)";
            }
        }
    }

    // Locate GPU thermal zone (prefer "gpu-thermal", fallback "tj-thermal")
    DIR* d = ::opendir("/sys/class/thermal");
    if (d) {
        std::string fallback;
        while (struct dirent* ent = ::readdir(d)) {
            if (std::strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            std::string base = std::string("/sys/class/thermal/") + ent->d_name;
            std::string t = read_small_file(base + "/type");
            if (t == "gpu-thermal" || t == "GPU-therm") {
                thermal_gpu_path_ = base + "/temp";
                break;
            }
            if (fallback.empty() && (t == "tj-thermal" || t.find("gpu") != std::string::npos)) {
                fallback = base + "/temp";
            }
        }
        ::closedir(d);
        if (thermal_gpu_path_.empty()) thermal_gpu_path_ = fallback;
    }
}

MetricsStore::SysSample MetricsStore::read_sys_sample() {
    SysSample s;
    // 1. CPU % from /proc/stat
    {
        std::ifstream f("/proc/stat");
        std::string tag;
        uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0, softirq = 0, steal = 0;
        if (f >> tag >> user >> nice >> sys >> idle >> iowait >> irq >> softirq >> steal) {
            uint64_t idle_all = idle + iowait;
            uint64_t total = user + nice + sys + idle_all + irq + softirq + steal;
            if (prev_cpu_total_ > 0 && total > prev_cpu_total_) {
                uint64_t dt = total - prev_cpu_total_;
                uint64_t di = (idle_all >= prev_cpu_idle_) ? (idle_all - prev_cpu_idle_) : 0;
                s.cpu_pct = 100.0 * static_cast<double>(dt - di) / static_cast<double>(dt);
            }
            prev_cpu_total_ = total;
            prev_cpu_idle_ = idle_all;
        }
    }

    // 2. RAM from /proc/meminfo
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t val = 0;
        std::string unit;
        uint64_t mem_total = 0, mem_avail = 0, mem_free = 0, cached = 0, buffers = 0, sreclaim = 0;
        while (f >> key >> val) {
            std::getline(f, unit);
            uint64_t bytes = val * 1024ULL;
            if (key == "MemTotal:") mem_total = bytes;
            else if (key == "MemAvailable:") mem_avail = bytes;
            else if (key == "MemFree:") mem_free = bytes;
            else if (key == "Cached:") cached = bytes;
            else if (key == "Buffers:") buffers = bytes;
            else if (key == "SReclaimable:") sreclaim = bytes;
        }
        s.ram_total = mem_total;
        uint64_t avail = mem_avail > 0 ? mem_avail : (mem_free + cached + buffers);
        s.ram_used = (mem_total > avail) ? (mem_total - avail) : 0;
        s.ram_page_cache = cached + sreclaim;
    }

    // 3. Disk read MB/s from /proc/diskstats
    {
        std::ifstream f("/proc/diskstats");
        std::string line;
        uint64_t read_sectors = 0;
        while (std::getline(f, line)) {
            std::istringstream iss(line);
            int maj = 0, min = 0;
            std::string dev;
            uint64_t rd_ios = 0, rd_merges = 0, rd_sec = 0;
            if (iss >> maj >> min >> dev >> rd_ios >> rd_merges >> rd_sec) {
                // Sum whole-disk block devices (nvmeXnY, vblkdevX, sdX, mmcblkX)
                if (dev.rfind("loop", 0) == 0 || dev.rfind("ram", 0) == 0) continue;
                if ((dev.rfind("nvme", 0) == 0 && dev.find('p') == std::string::npos) ||
                    (dev.rfind("vblkdev", 0) == 0 && dev.find('p') == std::string::npos) ||
                    (dev.rfind("sd", 0) == 0 && dev.size() == 3)) {
                    read_sectors += rd_sec;
                }
            }
        }
        auto now = std::chrono::steady_clock::now();
        if (prev_disk_read_sectors_ > 0 && read_sectors >= prev_disk_read_sectors_) {
            double dt = std::chrono::duration<double>(now - prev_disk_ts_).count();
            if (dt > 0.05) {
                s.disk_read_mb_s = (static_cast<double>(read_sectors - prev_disk_read_sectors_) * 512.0) /
                                   (1024.0 * 1024.0 * dt);
            }
        }
        prev_disk_read_sectors_ = read_sectors;
        prev_disk_ts_ = now;
    }

    // 4. GPU SM clock from devfreq
    {
        std::string freq_s = read_small_file("/sys/class/devfreq/gpu-0/cur_freq");
        if (!freq_s.empty()) {
            uint64_t hz = std::strtoull(freq_s.c_str(), nullptr, 10);
            s.gpu_sm_mhz = static_cast<int>(hz / 1000000ULL);
        }
    }

    // 5. GPU temp from thermal zone
    if (!thermal_gpu_path_.empty()) {
        std::string t_s = read_small_file(thermal_gpu_path_);
        if (!t_s.empty()) {
            double mc = std::strtod(t_s.c_str(), nullptr);
            s.gpu_temp_c = (mc > 200.0) ? (mc / 1000.0) : mc;
        }
    }

    return s;
}

void MetricsStore::start_sampler(EngineRunner* runner) {
    if (sampler_thread_.joinable()) return;
    sampler_stop_.store(false, std::memory_order_release);
    sampler_thread_ = std::thread(&MetricsStore::sampler_loop, this, runner);
}

void MetricsStore::stop_sampler() {
    sampler_stop_.store(true, std::memory_order_release);
    state_cv_.notify_all();
    log_cv_.notify_all();
    if (sampler_thread_.joinable()) sampler_thread_.join();
}

void MetricsStore::sampler_loop(EngineRunner* runner) {
    while (!sampler_stop_.load(std::memory_order_acquire)) {
        SysSample sys = read_sys_sample();
        EngineTelemetry tel = runner ? runner->telemetry() : EngineTelemetry{};
        {
            std::lock_guard<std::mutex> lk(mu_);
            last_sys_ = sys;

            auto push_hist = [](std::deque<double>& dq, double v) {
                dq.push_back(v);
                if (dq.size() > kHistLen) dq.pop_front();
            };

            push_hist(hist_tok_s_, tel.live_state == "generating" ? tel.live_tok_s : -1.0);
            push_hist(hist_prefill_tok_s_, tel.live_state == "reading" ? tel.live_prefill_tok_s : 0.0);
            push_hist(hist_gpu_util_, tel.gpu_util_pct);
            push_hist(hist_gpu_temp_, sys.gpu_temp_c);
            push_hist(hist_disk_read_, sys.disk_read_mb_s);

            if (hist_slot_tok_s_.size() < tel.slots.size()) {
                hist_slot_tok_s_.resize(tel.slots.size());
            }
            for (size_t i = 0; i < tel.slots.size(); ++i) {
                const auto& sl = tel.slots[i];
                double v = (sl.is_processing && sl.state == "decode") ? sl.tok_s : -1.0;
                push_hist(hist_slot_tok_s_[i], v);
            }
        }
        notify_state_changed();

        for (int i = 0; i < 10 && !sampler_stop_.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
}

void MetricsStore::notify_state_changed() {
    {
        std::lock_guard<std::mutex> lk(state_mu_);
        state_seq_ += 1;
    }
    state_cv_.notify_all();
}

void MetricsStore::wait_state_tick(uint64_t& last_seq, int timeout_ms,
                                   const std::atomic<bool>& stop_flag) {
    std::unique_lock<std::mutex> lk(state_mu_);
    state_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
        return state_seq_ != last_seq || stop_flag.load(std::memory_order_acquire) ||
               sampler_stop_.load(std::memory_order_acquire);
    });
    last_seq = state_seq_;
}

// ============================================================================
// Logs
// ============================================================================
void MetricsStore::log(const std::string& src, const std::string& lvl, const std::string& msg) {
    // Also mirror to stderr so systemd journald keeps full persistent logs
    std::fprintf(stderr, "[%s] %s\n", src.c_str(), msg.c_str());
    std::fflush(stderr);
    {
        std::lock_guard<std::mutex> lk(log_mu_);
        logs_.push_back(LogEntry{next_log_id_++, now_epoch_sec(), src, lvl, msg});
        if (logs_.size() > kMaxLogs) logs_.pop_front();
    }
    log_cv_.notify_all();
}

ojson MetricsStore::logs_snapshot(int64_t after_id, const std::string& client_instance) const {
    std::lock_guard<std::mutex> lk(log_mu_);
    bool reset = (!client_instance.empty() && client_instance != instance_id_);
    int64_t eff_after = reset ? 0 : after_id;
    bool dropped = (!reset && eff_after > 0 && !logs_.empty() && logs_.front().id > eff_after + 1);
    ojson arr = ojson::array();
    for (const auto& e : logs_) {
        if (e.id > eff_after) {
            arr.push_back(ojson{
                {"id", e.id},
                {"t", e.t},
                {"src", e.src},
                {"lvl", e.lvl},
                {"msg", e.msg},
            });
        }
    }
    int64_t next_id = logs_.empty() ? eff_after : logs_.back().id;
    return ojson{
        {"instance_id", instance_id_},
        {"reset", reset},
        {"dropped", dropped},
        {"next", next_id},
        {"lines", std::move(arr)},
    };
}

ojson MetricsStore::logs_wait_next(int64_t after_id, const std::string& client_instance,
                                   int timeout_ms, const std::atomic<bool>& stop_flag) {
    std::unique_lock<std::mutex> lk(log_mu_);
    bool reset = (!client_instance.empty() && client_instance != instance_id_);
    int64_t eff_after = reset ? 0 : after_id;
    auto has_new = [&]() {
        return reset || (!logs_.empty() && logs_.back().id > eff_after) ||
               stop_flag.load(std::memory_order_acquire) ||
               sampler_stop_.load(std::memory_order_acquire);
    };
    log_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), has_new);
    bool dropped = (!reset && eff_after > 0 && !logs_.empty() && logs_.front().id > eff_after + 1);
    ojson arr = ojson::array();
    for (const auto& e : logs_) {
        if (e.id > eff_after) {
            arr.push_back(ojson{
                {"id", e.id},
                {"t", e.t},
                {"src", e.src},
                {"lvl", e.lvl},
                {"msg", e.msg},
            });
        }
    }
    int64_t next_id = logs_.empty() ? eff_after : logs_.back().id;
    return ojson{
        {"instance_id", instance_id_},
        {"reset", reset},
        {"dropped", dropped},
        {"next", next_id},
        {"lines", std::move(arr)},
    };
}

// ============================================================================
// Normalization & Prometheus Renderer
// ============================================================================
std::string MetricsStore::normalize_endpoint(const std::string& path) {
    if (path == "/v1/chat/completions" || path == "/v1/completions" ||
        path == "/v1/messages" || path == "/v1/responses" ||
        path == "/v1/messages/count_tokens" || path == "/v1/responses/input_tokens") {
        return path;
    }
    return "other";
}

std::string MetricsStore::normalize_error_type(const std::string& etype) {
    if (etype == "context_length_exceeded" || etype == "invalid_image" ||
        etype == "invalid_json" || etype == "engine_error" || etype == "server_error") {
        return etype;
    }
    return "server_error";
}

std::string MetricsStore::normalize_finish_reason(const std::string& raw) {
    std::string s = unicode_strip(raw);
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (s == "stop" || s == "end_turn" || s == "completed" || s == "stop_sequence") return "stop";
    if (s == "length" || s == "max_tokens" || s == "max_output_tokens" || s == "incomplete") return "length";
    if (s == "tool_calls" || s == "tool_use") return "tool_calls";
    return "other";
}

void MetricsStore::record_token_count_request(const std::string& endpoint) {
    std::lock_guard<std::mutex> lk(mu_);
    token_count_requests_[normalize_endpoint(endpoint)] += 1;
}

void MetricsStore::record_non_inference_error(const std::string& endpoint, const std::string& error_type) {
    std::lock_guard<std::mutex> lk(mu_);
    errors_total_[{normalize_endpoint(endpoint), normalize_error_type(error_type)}] += 1;
}

std::string MetricsStore::render_prometheus(bool engine_up) const {
    std::lock_guard<std::mutex> lk(mu_);
    std::string out;
    out.reserve(16384);

    const double uptime = std::max(0.0, std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start_mono_).count());
    const int64_t running = (info_.max_slots > 0)
        ? std::min<int64_t>(requests_in_flight_, info_.max_slots)
        : requests_in_flight_;
    const int64_t waiting = (info_.max_slots > 0)
        ? std::max<int64_t>(0, requests_in_flight_ - info_.max_slots)
        : 0;
    const double hit_ratio = (prompt_tokens_total_ > 0)
        ? (static_cast<double>(prompt_tokens_cached_total_) / static_cast<double>(prompt_tokens_total_))
        : 0.0;
    const double dec_al = (decode_verify_steps_total_ > 0)
        ? (static_cast<double>(completed_generation_tokens_total_) / static_cast<double>(decode_verify_steps_total_))
        : 0.0;

    auto line = [&](const std::string& s) { out.append(s).append("\n"); };

    line("# HELP pico_qwen4_info Static server configuration metadata.");
    line("# TYPE pico_qwen4_info gauge");
    line("pico_qwen4_info{model=\"" + escape_prom_label(info_.alias) +
         "\",max_context=\"" + std::to_string(info_.max_context) +
         "\",max_slots=\"" + std::to_string(info_.max_slots) + "\"} 1");

    line("# HELP pico_qwen4_uptime_seconds HTTP server process uptime in seconds.");
    line("# TYPE pico_qwen4_uptime_seconds gauge");
    line("pico_qwen4_uptime_seconds " + fmt_f6(uptime));

    line("# HELP pico_qwen4_engine_up Whether the in-process pico-qwen4 engine is healthy (1=up, 0=down).");
    line("# TYPE pico_qwen4_engine_up gauge");
    line(std::string("pico_qwen4_engine_up ") + (engine_up ? "1" : "0"));

    line("# HELP pico_qwen4_max_slots Configured maximum concurrent engine slots (0 if unspecified).");
    line("# TYPE pico_qwen4_max_slots gauge");
    line("pico_qwen4_max_slots " + std::to_string(info_.max_slots));

    line("# HELP pico_qwen4_max_context_tokens Configured maximum context length per slot in tokens.");
    line("# TYPE pico_qwen4_max_context_tokens gauge");
    line("pico_qwen4_max_context_tokens " + std::to_string(info_.max_context));

    line("# HELP pico_qwen4_requests_in_flight Total inference requests currently submitted to the engine (running + waiting).");
    line("# TYPE pico_qwen4_requests_in_flight gauge");
    line("pico_qwen4_requests_in_flight " + std::to_string(requests_in_flight_));

    line("# HELP pico_qwen4_requests_running Estimated inference requests actively occupying engine slots.");
    line("# TYPE pico_qwen4_requests_running gauge");
    line("pico_qwen4_requests_running " + std::to_string(running));

    line("# HELP pico_qwen4_requests_waiting Estimated inference requests queued waiting for an engine slot.");
    line("# TYPE pico_qwen4_requests_waiting gauge");
    line("pico_qwen4_requests_waiting " + std::to_string(waiting));

    line("# HELP pico_qwen4_requests_prefilling In-flight inference requests waiting for their first output token.");
    line("# TYPE pico_qwen4_requests_prefilling gauge");
    line("pico_qwen4_requests_prefilling " + std::to_string(requests_prefilling_));

    line("# HELP pico_qwen4_requests_decoding In-flight inference requests actively streaming output tokens.");
    line("# TYPE pico_qwen4_requests_decoding gauge");
    line("pico_qwen4_requests_decoding " + std::to_string(requests_decoding_));

    line("# HELP pico_qwen4_requests_total Total inference requests by endpoint, stream mode, and terminal status.");
    line("# TYPE pico_qwen4_requests_total counter");
    for (const auto& [k, cnt] : requests_total_) {
        line("pico_qwen4_requests_total{endpoint=\"" + escape_prom_label(std::get<0>(k)) +
             "\",stream=\"" + std::get<1>(k) + "\",status=\"" + std::get<2>(k) + "\"} " + std::to_string(cnt));
    }

    line("# HELP pico_qwen4_request_finish_reason_total Completed inference requests by normalized finish reason.");
    line("# TYPE pico_qwen4_request_finish_reason_total counter");
    for (const auto& [fin, cnt] : finish_reasons_) {
        line("pico_qwen4_request_finish_reason_total{finish_reason=\"" + escape_prom_label(fin) + "\"} " + std::to_string(cnt));
    }

    line("# HELP pico_qwen4_request_errors_total Total failed HTTP requests by endpoint and error type.");
    line("# TYPE pico_qwen4_request_errors_total counter");
    for (const auto& [k, cnt] : errors_total_) {
        line("pico_qwen4_request_errors_total{endpoint=\"" + escape_prom_label(k.first) +
             "\",error_type=\"" + escape_prom_label(k.second) + "\"} " + std::to_string(cnt));
    }

    line("# HELP pico_qwen4_token_count_requests_total Total token-counting API requests by endpoint.");
    line("# TYPE pico_qwen4_token_count_requests_total counter");
    for (const auto& [ep, cnt] : token_count_requests_) {
        line("pico_qwen4_token_count_requests_total{endpoint=\"" + escape_prom_label(ep) + "\"} " + std::to_string(cnt));
    }

    line("# HELP pico_qwen4_prompt_tokens_total Cumulative full prompt tokens across completed requests (includes cached prefix).");
    line("# TYPE pico_qwen4_prompt_tokens_total counter");
    line("pico_qwen4_prompt_tokens_total " + std::to_string(prompt_tokens_total_));

    line("# HELP pico_qwen4_prompt_tokens_cached_total Cumulative prompt tokens reused from GPU prefix cache.");
    line("# TYPE pico_qwen4_prompt_tokens_cached_total counter");
    line("pico_qwen4_prompt_tokens_cached_total " + std::to_string(prompt_tokens_cached_total_));

    line("# HELP pico_qwen4_prompt_tokens_computed_total Cumulative uncached prompt tokens actually computed by prefill.");
    line("# TYPE pico_qwen4_prompt_tokens_computed_total counter");
    line("pico_qwen4_prompt_tokens_computed_total " + std::to_string(prompt_tokens_computed_total_));

    line("# HELP pico_qwen4_prefix_cache_hit_ratio Cumulative prompt token prefix-cache hit ratio (0..1).");
    line("# TYPE pico_qwen4_prefix_cache_hit_ratio gauge");
    line("pico_qwen4_prefix_cache_hit_ratio " + fmt_f6(hit_ratio));

    line("# HELP pico_qwen4_generation_tokens_total Cumulative output tokens generated (incremented live as tokens stream).");
    line("# TYPE pico_qwen4_generation_tokens_total counter");
    line("pico_qwen4_generation_tokens_total " + std::to_string(generation_tokens_total_));

    line("# HELP pico_qwen4_completed_generation_tokens_total Cumulative output tokens over completed requests (aligned with decode_seconds and verify_steps).");
    line("# TYPE pico_qwen4_completed_generation_tokens_total counter");
    line("pico_qwen4_completed_generation_tokens_total " + std::to_string(completed_generation_tokens_total_));

    line("# HELP pico_qwen4_decode_verify_steps_total Cumulative engine decode/DFlash2 verify steps over completed requests.");
    line("# TYPE pico_qwen4_decode_verify_steps_total counter");
    line("pico_qwen4_decode_verify_steps_total " + std::to_string(decode_verify_steps_total_));

    line("# HELP pico_qwen4_decode_tokens_per_step_avg Cumulative average output tokens emitted per verify step (DFlash2 acceptance length).");
    line("# TYPE pico_qwen4_decode_tokens_per_step_avg gauge");
    line("pico_qwen4_decode_tokens_per_step_avg " + fmt_f6(dec_al));

    ttft_seconds_.append_prometheus(out, "pico_qwen4_time_to_first_token_seconds",
                                    "End-to-end HTTP time to first token (TTFT) in seconds for completed requests.");
    prefill_seconds_.append_prometheus(out, "pico_qwen4_request_prefill_seconds",
                                       "Engine-measured GPU prefill duration in seconds for completed requests.");
    decode_seconds_.append_prometheus(out, "pico_qwen4_request_decode_seconds",
                                      "Engine-measured GPU decode duration in seconds for completed requests.");
    e2e_seconds_.append_prometheus(out, "pico_qwen4_request_duration_seconds",
                                   "End-to-end HTTP request wall-clock duration in seconds for completed requests.");
    itl_seconds_.append_prometheus(out, "pico_qwen4_inter_token_latency_seconds",
                                   "Observed inter-token arrival latency in seconds between consecutive streamed tokens.");

    line("# HELP pico_qwen4_vision_requests_total Completed inference requests containing at least one image.");
    line("# TYPE pico_qwen4_vision_requests_total counter");
    line("pico_qwen4_vision_requests_total " + std::to_string(vision_requests_total_));

    line("# HELP pico_qwen4_vision_images_total Total images preprocessed across multimodal requests.");
    line("# TYPE pico_qwen4_vision_images_total counter");
    line("pico_qwen4_vision_images_total " + std::to_string(vision_images_total_));

    line("# HELP pico_qwen4_vision_image_tokens_total Total merged visual tokens expanded across multimodal requests.");
    line("# TYPE pico_qwen4_vision_image_tokens_total counter");
    line("pico_qwen4_vision_image_tokens_total " + std::to_string(vision_image_tokens_total_));

    vision_preprocess_seconds_.append_prometheus(out, "pico_qwen4_vision_preprocess_seconds",
                                                 "CPU image decode, smart_resize, and BF16 patchify latency in seconds.");
    vision_prefill_seconds_.append_prometheus(out, "pico_qwen4_vision_prefill_seconds",
                                              "Engine-measured GPU prefill duration (including ViT encoding) in seconds for multimodal requests.");

    if (vllm_compat_) {
        const std::string mlbl = "model_name=\"" + escape_prom_label(info_.alias) + "\"";
        const std::string mbrace = "{" + mlbl + "}";

        line("# HELP vllm:num_requests_running Number of requests currently running on GPU.");
        line("# TYPE vllm:num_requests_running gauge");
        line("vllm:num_requests_running" + mbrace + " " + std::to_string(running));

        line("# HELP vllm:num_requests_waiting Number of requests waiting to be processed.");
        line("# TYPE vllm:num_requests_waiting gauge");
        line("vllm:num_requests_waiting" + mbrace + " " + std::to_string(waiting));

        line("# HELP vllm:num_preemptions_total Cumulative number of preemptions from the engine.");
        line("# TYPE vllm:num_preemptions_total counter");
        line("vllm:num_preemptions_total" + mbrace + " 0");

        line("# HELP vllm:prompt_tokens_total Number of prefill tokens processed.");
        line("# TYPE vllm:prompt_tokens_total counter");
        line("vllm:prompt_tokens_total" + mbrace + " " + std::to_string(prompt_tokens_total_));

        line("# HELP vllm:prompt_tokens_cached_total Number of prefill tokens served from prefix cache.");
        line("# TYPE vllm:prompt_tokens_cached_total counter");
        line("vllm:prompt_tokens_cached_total" + mbrace + " " + std::to_string(prompt_tokens_cached_total_));

        line("# HELP vllm:prompt_tokens_by_source_total Number of prefill tokens broken down by compute vs prefix cache hit.");
        line("# TYPE vllm:prompt_tokens_by_source_total counter");
        line("vllm:prompt_tokens_by_source_total{" + mlbl + ",source=\"local_compute\"} " + std::to_string(prompt_tokens_computed_total_));
        line("vllm:prompt_tokens_by_source_total{" + mlbl + ",source=\"local_cache_hit\"} " + std::to_string(prompt_tokens_cached_total_));

        line("# HELP vllm:generation_tokens_total Number of generation tokens processed.");
        line("# TYPE vllm:generation_tokens_total counter");
        line("vllm:generation_tokens_total" + mbrace + " " + std::to_string(generation_tokens_total_));

        line("# HELP vllm:prefix_cache_queries_total Number of prefix cache queries in terms of tokens.");
        line("# TYPE vllm:prefix_cache_queries_total counter");
        line("vllm:prefix_cache_queries_total" + mbrace + " " + std::to_string(prompt_tokens_total_));

        line("# HELP vllm:prefix_cache_hits_total Number of prefix cache hits in terms of tokens.");
        line("# TYPE vllm:prefix_cache_hits_total counter");
        line("vllm:prefix_cache_hits_total" + mbrace + " " + std::to_string(prompt_tokens_cached_total_));

        line("# HELP vllm:request_success_total Count of successfully processed requests.");
        line("# TYPE vllm:request_success_total counter");
        for (const auto& [fin, cnt] : finish_reasons_) {
            line("vllm:request_success_total{" + mlbl + ",finished_reason=\"" + escape_prom_label(fin) + "\"} " + std::to_string(cnt));
        }

        ttft_seconds_.append_prometheus(out, "vllm:time_to_first_token_seconds",
                                        "Histogram of time to first token in seconds.", mlbl);
        e2e_seconds_.append_prometheus(out, "vllm:e2e_request_latency_seconds",
                                       "Histogram of end to end request latency in seconds.", mlbl);
        itl_seconds_.append_prometheus(out, "vllm:inter_token_latency_seconds",
                                       "Histogram of inter-token latency in seconds.", mlbl);
        prefill_seconds_.append_prometheus(out, "vllm:request_prefill_time_seconds",
                                           "Histogram of time spent in PREFILL phase for request.", mlbl);

        line("# HELP vllm:request_prefill_kv_computed_tokens Summary of uncached prompt tokens computed during prefill.");
        line("# TYPE vllm:request_prefill_kv_computed_tokens summary");
        line("vllm:request_prefill_kv_computed_tokens_sum" + mbrace + " " + std::to_string(prefill_kv_computed_tokens_sum_));
        line("vllm:request_prefill_kv_computed_tokens_count" + mbrace + " " + std::to_string(prefill_kv_computed_tokens_count_));

        if (info_.max_slots > 0 && info_.max_context > 0) {
            int64_t kv_sz = static_cast<int64_t>(info_.max_slots) * info_.max_context;
            line("# HELP vllm:cache_config_info Information of the KV cache configuration.");
            line("# TYPE vllm:cache_config_info gauge");
            line("vllm:cache_config_info{" + mlbl + ",kv_cache_size_tokens=\"" + std::to_string(kv_sz) + "\"} 1");
        }
    }

    return out;
}

// ============================================================================
// Basalt Web UI State / Slots / Pricing / Totals
// ============================================================================
void MetricsStore::set_pricing(double in_per_m, double out_per_m,
                               std::optional<double> cw_per_m, std::optional<double> ch_per_m) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        price_input_per_m_ = std::max(0.0, in_per_m);
        price_output_per_m_ = std::max(0.0, out_per_m);
        price_cache_write_per_m_ = cw_per_m;
        price_cache_hit_per_m_ = ch_per_m;
    }
    notify_state_changed();
}

void MetricsStore::reset_totals() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        totals_since_ = now_epoch_sec();
        tot_requests_ = 0;
        tot_written_ = 0;
        tot_prompt_ = 0;
        tot_reused_ = 0;
        tot_prompt_ms_ = 0.0;
        tot_decode_ms_ = 0.0;
    }
    notify_state_changed();
}

void MetricsStore::set_live_phase(const std::string& phase) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (live_phase_ == phase) return;
        live_phase_ = phase;
    }
    notify_state_changed();
}

ojson MetricsStore::build_slots_json(const EngineTelemetry& tel) const {
    ojson arr = ojson::array();
    for (const auto& s : tel.slots) {
        ojson o = ojson::object();
        o["id"] = s.id;
        o["is_processing"] = s.is_processing;
        o["state"] = s.state;
        if (!s.api.empty()) o["api"] = s.api;
        if (!s.path.empty()) o["path"] = s.path;
        o["prompt_tokens"] = s.prompt_tokens;
        o["reused"] = s.reused;
        o["prefill_done"] = s.prefill_done;
        o["generated"] = s.generated;
        if (s.max_tokens > 0) o["max_tokens"] = s.max_tokens;
        o["ctx_used"] = s.ctx_used;
        o["n_ctx"] = s.n_ctx;
        if (s.started > 0.0) o["started"] = s.started;
        if (s.ttft_s >= 0.0) o["ttft_s"] = s.ttft_s;
        if (s.prompt_ms >= 0.0) o["prompt_ms"] = s.prompt_ms;
        o["tok_s"] = s.tok_s;
        if (s.draft_len > 0.0) o["draft_len"] = s.draft_len;
        if (s.drafts_offered > 0) {
            o["drafts_offered"] = s.drafts_offered;
            o["drafts_accepted"] = s.drafts_accepted;
        }
        arr.push_back(std::move(o));
    }
    return arr;
}

ojson MetricsStore::build_basalt_state(const EngineTelemetry& tel) const {
    std::lock_guard<std::mutex> lk(mu_);

    int active_slots = 0;
    for (const auto& s : tel.slots) {
        if (s.is_processing) ++active_slots;
    }
    int total_slots = std::max(info_.max_slots, static_cast<int>(tel.slots.size()));

    // Single-model dedicated server: empty models list hides multi-model picker & Unload button
    ojson models = ojson::array();

    ojson engine = ojson{
        {"model", info_.alias},
        {"version", info_.version},
        {"commit", info_.commit},
        {"expert_slots", info_.expert_total},
        {"expert_total", info_.expert_total},
        {"max_context", info_.max_context},
        {"max_slots", total_slots},
        {"kv_dtype", info_.kv_dtype},
        {"dense_dtype", info_.dense_dtype},
        {"dflash2", info_.enable_dflash},
        {"vision", info_.enable_vision},
        {"lora", info_.has_lora},
    };

    ojson queue_arr = ojson::array();
    for (const auto& q : tel.queue) {
        queue_arr.push_back(ojson{
            {"api", q.api},
            {"path", q.path},
            {"prompt_tokens", q.prompt_tokens},
            {"waited_s", q.waited_s},
        });
    }

    ojson live = ojson{
        {"state", tel.live_state},
        {"phase", (active_slots == 1 && tel.live_state == "generating") ? live_phase_ : ""},
        {"tok_s", tel.live_tok_s},
        {"prefill_tok_s_mean", tel.live_prefill_tok_s},
        {"queued", static_cast<int>(tel.queue.size())},
        {"queue", std::move(queue_arr)},
        {"slots", ojson{{"active", active_slots}, {"total", total_slots}}},
    };

    ojson reqs = ojson::array();
    for (const auto& r : recent_reqs_) {
        ojson ro = ojson{
            {"id", r.id},
            {"time", r.time},
            {"api", r.api},
            {"path", r.path},
            {"slot", r.slot},
            {"prompt_tokens", r.prompt_tokens},
            {"reused", r.reused},
            {"output_tokens", r.output_tokens},
            {"prompt_ms", r.prompt_ms},
            {"decode_ms", r.decode_ms},
            {"duration_s", r.duration_s},
            {"ttft_s", r.ttft_s},
            {"decode_tok_s", r.decode_tok_s},
        };
        if (r.draft_len > 0.0) ro["draft_len"] = r.draft_len;
        if (r.drafts_offered > 0) {
            ro["drafts_offered"] = r.drafts_offered;
            ro["drafts_accepted"] = r.drafts_accepted;
        }
        reqs.push_back(std::move(ro));
    }

    ojson best = ojson::object();
    if (best_decode_.valid) {
        best["decode"] = ojson{
            {"tok_s", best_decode_.tok_s},
            {"id", best_decode_.id},
            {"output_tokens", best_decode_.tokens},
            {"time", best_decode_.time},
        };
    }
    if (best_prefill_.valid) {
        best["prefill"] = ojson{
            {"tok_s", best_prefill_.tok_s},
            {"id", best_prefill_.id},
            {"read_tokens", best_prefill_.tokens},
            {"time", best_prefill_.time},
        };
    }

    const double cw = price_cache_write_per_m_.value_or(price_input_per_m_);
    const double ch = price_cache_hit_per_m_.value_or(price_input_per_m_);
    const uint64_t held = std::min(tot_reused_, tot_prompt_);
    const double cost_usd = (static_cast<double>(tot_prompt_ - held) * cw +
                             static_cast<double>(held) * ch +
                             static_cast<double>(tot_written_) * price_output_per_m_) / 1e6;

    ojson totals = ojson{
        {"since", totals_since_},
        {"requests", tot_requests_},
        {"written", tot_written_},
        {"prompt", tot_prompt_},
        {"reused", tot_reused_},
        {"prompt_ms", tot_prompt_ms_},
        {"decode_ms", tot_decode_ms_},
        {"cost_usd", cost_usd},
        {"cost_input_per_million", price_input_per_m_},
        {"cost_output_per_million", price_output_per_m_},
        {"cost_cache_write_per_million", price_cache_write_per_m_.has_value() ? ojson(*price_cache_write_per_m_) : ojson(nullptr)},
        {"cost_cache_hit_per_million", price_cache_hit_per_m_.has_value() ? ojson(*price_cache_hit_per_m_) : ojson(nullptr)},
    };

    uint64_t vram_other = 0;
    if (tel.gpu_mem_used > tel.gpu_vram_experts + tel.gpu_vram_kv) {
        vram_other = tel.gpu_mem_used - tel.gpu_vram_experts - tel.gpu_vram_kv;
    }
    ojson gpu0 = ojson{
        {"index", 0},
        {"util", tel.gpu_util_pct},
        {"temp", last_sys_.gpu_temp_c},
        {"mem_used", tel.gpu_mem_used},
        {"mem_total", tel.gpu_mem_total},
        {"vram_parts", ojson{
            {"experts", tel.gpu_vram_experts},
            {"kv", tel.gpu_vram_kv},
            {"other", vram_other},
        }},
        {"sm_clock", last_sys_.gpu_sm_mhz > 0 ? ojson(last_sys_.gpu_sm_mhz) : ojson(nullptr)},
        {"expert_slots", info_.expert_total},
        {"throttle", ""},
    };

    ojson disk_hist = ojson::array();
    for (double v : hist_disk_read_) disk_hist.push_back(v);

    ojson hardware = ojson{
        {"gpus", ojson::array({std::move(gpu0)})},
        {"cpu", last_sys_.cpu_pct},
        {"ram_total", last_sys_.ram_total},
        {"ram_used", last_sys_.ram_used},
        {"ram_parts", ojson{
            {"experts", 0},
            {"other", last_sys_.ram_used},
            {"page_cache", last_sys_.ram_page_cache},
        }},
        {"disk_read_mb", last_sys_.disk_read_mb_s},
        {"disk_hist", std::move(disk_hist)},
    };

    ojson hardware_static = ojson{
        {"gpus", ojson::array({ojson{{"index", 0}, {"name", info_.gpu_name}}})},
        {"cpu_name", cpu_name_},
        {"driver", info_.driver_version.empty() ? "Tegra" : info_.driver_version},
        {"cuda", info_.cuda_version},
    };

    auto dq_to_json = [](const std::deque<double>& dq, bool neg_as_null) {
        ojson a = ojson::array();
        for (double v : dq) {
            if (neg_as_null && v < 0.0) a.push_back(nullptr);
            else a.push_back(v);
        }
        return a;
    };

    ojson slot_hist = ojson::array();
    for (const auto& sdq : hist_slot_tok_s_) {
        slot_hist.push_back(dq_to_json(sdq, true));
    }

    ojson history = ojson{
        {"tok_s", dq_to_json(hist_tok_s_, true)},
        {"prefill_tok_s_mean", dq_to_json(hist_prefill_tok_s_, false)},
        {"slot_tok_s", std::move(slot_hist)},
        {"gpus", ojson::array({
            ojson{
                {"index", 0},
                {"util", dq_to_json(hist_gpu_util_, false)},
                {"power", ojson::array()},
                {"temp", dq_to_json(hist_gpu_temp_, false)},
            }
        })},
    };

    return ojson{
        {"models", std::move(models)},
        {"engine", std::move(engine)},
        {"live", std::move(live)},
        {"slots", build_slots_json(tel)},
        {"requests", std::move(reqs)},
        {"best", std::move(best)},
        {"totals", std::move(totals)},
        {"hardware", std::move(hardware)},
        {"hardware_static", std::move(hardware_static)},
        {"history", std::move(history)},
    };
}

// ============================================================================
// API Request Monitor (/api/monitor)
// ============================================================================
std::pair<std::string, bool> MetricsStore::truncate_monitor(const std::string& s) {
    if (s.size() <= kMaxMonitorChars) return {s, false};
    return {s.substr(0, kMaxMonitorChars), true};
}

ojson MetricsStore::extract_offered_tools(const ojson& tools) {
    ojson out = ojson::array();
    if (!tools.is_array()) return out;
    size_t count = 0;
    for (const auto& tool : tools) {
        if (count >= 128) break;
        if (!tool.is_object()) continue;
        const ojson& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
        std::string name;
        if (fn.contains("name") && fn["name"].is_string()) name = fn["name"].get<std::string>();
        else if (tool.contains("type") && tool["type"].is_string()) name = tool["type"].get<std::string>();
        if (name.empty()) continue;

        const ojson empty_obj = ojson::object();
        const ojson* schema = &empty_obj;
        if (fn.contains("parameters") && fn["parameters"].is_object()) schema = &fn["parameters"];
        else if (fn.contains("input_schema") && fn["input_schema"].is_object()) schema = &fn["input_schema"];

        std::vector<std::string> req_list;
        if (schema->contains("required") && (*schema)["required"].is_array()) {
            for (const auto& r : (*schema)["required"]) {
                if (r.is_string()) req_list.push_back(r.get<std::string>());
            }
        }
        ojson params = ojson::array();
        if (schema->contains("properties") && (*schema)["properties"].is_object()) {
            size_t pc = 0;
            for (auto it = (*schema)["properties"].begin(); it != (*schema)["properties"].end() && pc < 64; ++it, ++pc) {
                std::string pdesc;
                if (it.value().is_object() && it.value().contains("description") && it.value()["description"].is_string()) {
                    pdesc = collapse_line(it.value()["description"].get_ref<const std::string&>());
                }
                bool is_req = std::find(req_list.begin(), req_list.end(), it.key()) != req_list.end();
                params.push_back(ojson{
                    {"name", it.key()},
                    {"type", schema_type_str(it.value())},
                    {"required", is_req},
                    {"description", std::move(pdesc)},
                });
            }
        }
        std::string desc;
        if (fn.contains("description") && fn["description"].is_string()) {
            desc = collapse_line(fn["description"].get_ref<const std::string&>());
        }
        out.push_back(ojson{
            {"name", std::move(name)},
            {"description", std::move(desc)},
            {"params", std::move(params)},
        });
        ++count;
    }
    return out;
}

std::string MetricsStore::monitor_begin(const std::string& path, const std::string& model,
                                        const ojson& req_body, bool stream) {
    MonitorRecord rec;
    rec.id = random_hex(12);
    rec.path = path;
    rec.model = model.empty() ? info_.alias : model;
    rec.started_at = now_epoch_sec();
    rec.clock0 = std::chrono::steady_clock::now();
    rec.state = "queued";
    rec.stream = stream;

    if (req_body.is_object()) {
        if (req_body.contains("response_format") && req_body["response_format"].is_object() &&
            req_body["response_format"].contains("type") && req_body["response_format"]["type"].is_string()) {
            rec.response_format = req_body["response_format"]["type"].get<std::string>();
        }
        if (req_body.contains("tools")) {
            rec.tools = extract_offered_tools(req_body["tools"]);
        }
    }
    std::string raw_in = req_body.dump(2, ' ', false, nlohmann::json::error_handler_t::replace);
    auto [trunc_in, cut] = truncate_monitor(raw_in);
    rec.input = std::move(trunc_in);
    rec.input_truncated = cut;

    std::string id = rec.id;
    std::lock_guard<std::mutex> lk(mon_mu_);
    mon_records_.push_back(std::move(rec));
    if (mon_records_.size() > kMaxMonitorRecords) mon_records_.pop_front();
    return id;
}

void MetricsStore::monitor_append_delta(const std::string& id,
                                        std::string_view content,
                                        std::string_view reasoning) {
    if (id.empty() || (content.empty() && reasoning.empty())) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            if (it->first_token_s < 0.0) {
                it->first_token_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                it->state = "generating";
            }
            if (!content.empty() && !it->output_truncated) {
                if (it->output.size() + content.size() <= kMaxMonitorChars) {
                    it->output.append(content.data(), content.size());
                } else {
                    size_t take = kMaxMonitorChars - it->output.size();
                    it->output.append(content.data(), take);
                    it->output_truncated = true;
                }
            }
            if (!reasoning.empty() && !it->reasoning_truncated) {
                if (it->reasoning.size() + reasoning.size() <= kMaxMonitorChars) {
                    it->reasoning.append(reasoning.data(), reasoning.size());
                } else {
                    size_t take = kMaxMonitorChars - it->reasoning.size();
                    it->reasoning.append(reasoning.data(), take);
                    it->reasoning_truncated = true;
                }
            }
            break;
        }
    }
}

void MetricsStore::monitor_record_tool_call(const std::string& id,
                                            const std::string& call_id,
                                            const std::string& name,
                                            const std::string& arguments) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            if (it->first_token_s < 0.0) {
                it->first_token_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                it->state = "generating";
            }
            if (it->tool_calls.size() < 64) {
                auto [a, cut] = truncate_monitor(arguments);
                it->tool_calls.push_back(MonitorRecord::CallItem{call_id, name, std::move(a)});
                it->tool_calls_truncated = it->tool_calls_truncated || cut;
            }
            break;
        }
    }
}

void MetricsStore::monitor_set_json_response(const std::string& id, int http_status,
                                             const ojson& resp_obj, const std::string& err_msg) {
    if (id.empty()) return;
    std::string raw = resp_obj.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
    auto [body, cut] = truncate_monitor(raw);
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->id == id) {
            it->http_status = http_status;
            it->response = std::move(body);
            it->response_truncated = cut;
            if (http_status >= 400 || !err_msg.empty()) {
                it->error_msg = err_msg.empty() ? ("HTTP " + std::to_string(http_status)) : err_msg;
                it->state = "error";
            }
            break;
        }
    }
}

void MetricsStore::monitor_finish(const std::string& id, int http_status,
                                  const ojson& usage, const ojson& timings,
                                  const std::string& err_msg) {
    if (id.empty()) return;
    std::lock_guard<std::mutex> lk(mon_mu_);
    for (auto it = mon_records_.begin(); it != mon_records_.end(); ++it) {
        if (it->id == id) {
            if (it->cleared) {
                mon_records_.erase(it);
                return;
            }
            if (it->finished_at < 0.0) {
                it->finished_at = now_epoch_sec();
                it->wallclock_s = std::round(
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - it->clock0).count() * 1000.0) / 1000.0;
                if (http_status > 0) it->http_status = http_status;
                else if (it->http_status == 0 && it->state != "error") it->http_status = 200;
                if (!err_msg.empty()) {
                    it->error_msg = err_msg;
                    it->state = "error";
                } else if (it->state != "error") {
                    it->state = "completed";
                }
                if (usage.is_object() && !usage.empty()) it->usage = usage;
                if (timings.is_object() && !timings.empty()) it->timings = timings;
            }
            return;
        }
    }
}

int MetricsStore::monitor_clear() {
    std::lock_guard<std::mutex> lk(mon_mu_);
    std::deque<MonitorRecord> running;
    for (auto& r : mon_records_) {
        if (r.finished_at < 0.0) {
            r.cleared = true;
            running.push_back(std::move(r));
        }
    }
    mon_records_.swap(running);
    return static_cast<int>(mon_records_.size());
}

ojson MetricsStore::monitor_snapshot(const std::string& request_id) const {
    std::lock_guard<std::mutex> lk(mon_mu_);
    auto to_summary = [](const MonitorRecord& r) -> ojson {
        return ojson{
            {"id", r.id},
            {"path", r.path},
            {"model", r.model},
            {"started_at", r.started_at},
            {"finished_at", r.finished_at >= 0.0 ? ojson(r.finished_at) : ojson(nullptr)},
            {"state", r.state},
            {"stream", r.stream},
            {"response_format", r.response_format.empty() ? ojson(nullptr) : ojson(r.response_format)},
            {"input_truncated", r.input_truncated},
            {"output_truncated", r.output_truncated},
            {"reasoning_truncated", r.reasoning_truncated},
            {"response_truncated", r.response_truncated},
            {"tool_calls_truncated", r.tool_calls_truncated},
            {"error", r.error_msg.empty() ? ojson(nullptr) : ojson{{"message", r.error_msg}}},
            {"http_status", r.http_status > 0 ? ojson(r.http_status) : ojson(nullptr)},
            {"usage", r.usage},
            {"timings", r.timings},
            {"wallclock_s", r.wallclock_s >= 0.0 ? ojson(r.wallclock_s) : ojson(nullptr)},
            {"first_token_s", r.first_token_s >= 0.0 ? ojson(r.first_token_s) : ojson(nullptr)},
        };
    };

    if (!request_id.empty()) {
        for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
            if (it->id == request_id) {
                ojson d = to_summary(*it);
                d["input"] = it->input;
                d["output"] = it->output;
                d["reasoning"] = it->reasoning;
                d["response"] = it->response;
                d["tools"] = it->tools;
                ojson tcs = ojson::array();
                for (const auto& tc : it->tool_calls) {
                    tcs.push_back(ojson{{"id", tc.id}, {"name", tc.name}, {"arguments", tc.arguments}});
                }
                d["tool_calls"] = std::move(tcs);
                return d;
            }
        }
        return ojson(nullptr);
    }

    int in_flight = 0;
    ojson arr = ojson::array();
    for (auto it = mon_records_.rbegin(); it != mon_records_.rend(); ++it) {
        if (it->finished_at < 0.0) ++in_flight;
        arr.push_back(to_summary(*it));
    }
    return ojson{
        {"capacity", static_cast<int>(kMaxMonitorRecords)},
        {"in_flight", in_flight},
        {"records", std::move(arr)},
    };
}

}  // namespace pico_http
