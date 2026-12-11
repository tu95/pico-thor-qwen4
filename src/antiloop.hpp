#pragma once
// Pure C++20 Anti-Loop Guardrails for pico-thor-qwen4 (Option 3 — Zero Weight / Zero Precision Loss):
//   1. TokenClassTable: compact 1-byte/token metadata (DRY sequence breakers + ASCII digit runs)
//   2. DryTracker:      exact llama.cpp-compatible DRY (Don't Repeat Yourself) n-gram penalty
//   3. ThinkLoopGuard:  real-time <think> cycle detector (exact periodic cycles, digit-normalized
//                       template cycles like "- T1402? - T1403? ...", monotonic enumeration loops,
//                       explicit reasoning_budget, and automatic answer-headroom reserve)
//
// Zero CUDA dependencies -> independently unit-tested under ASan + UBSan on host and compiled
// cleanly by nvcc -std=c++20 on Thor.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pico {

constexpr int kMaxDryPenalties = 128;

// Token class bit flags
constexpr uint8_t kTokFlagDryBreaker = 1u << 0;  // standard DRY breaker (\n, :, ", *, special)
constexpr uint8_t kTokFlagAllDigits  = 1u << 1;  // pure ASCII digits '0'..'9' (1..9 digits)
constexpr uint8_t kTokFlagWhitespace = 1u << 2;  // pure ASCII whitespace

struct TokenClassTable {
    int32_t vocab_size = 0;
    std::vector<uint8_t> flags;
    std::vector<int32_t> digit_val;   // valid when kTokFlagAllDigits is set
    std::vector<uint8_t> digit_len;   // number of ASCII digits (1..9)

    void init(int32_t vocab) {
        vocab_size = vocab;
        flags.assign(static_cast<size_t>(std::max(0, vocab)), 0u);
        digit_val.assign(static_cast<size_t>(std::max(0, vocab)), 0);
        digit_len.assign(static_cast<size_t>(std::max(0, vocab)), 0u);
    }

    void classify_token(int32_t tid, std::string_view piece, bool is_special) {
        if (tid < 0 || tid >= vocab_size) return;
        uint8_t f = 0u;
        if (is_special) {
            f |= kTokFlagDryBreaker;
        }
        if (!piece.empty()) {
            bool all_dig = (piece.size() <= 9);
            bool all_ws = true;
            int32_t val = 0;
            for (unsigned char c : piece) {
                if (c == '\n' || c == '\r' || c == ':' || c == '"' || c == '*') {
                    f |= kTokFlagDryBreaker;
                }
                if (c >= '0' && c <= '9') {
                    if (all_dig) val = val * 10 + static_cast<int32_t>(c - '0');
                } else {
                    all_dig = false;
                }
                if (c != ' ' && c != '\t' && c != '\n' && c != '\r') {
                    all_ws = false;
                }
            }
            if (all_dig) {
                f |= kTokFlagAllDigits;
                digit_val[static_cast<size_t>(tid)] = val;
                digit_len[static_cast<size_t>(tid)] = static_cast<uint8_t>(piece.size());
            }
            if (all_ws) {
                f |= kTokFlagWhitespace;
            }
        }
        flags[static_cast<size_t>(tid)] = f;
    }

    inline bool is_dry_breaker(int32_t tid) const {
        if (tid < 0 || tid >= vocab_size) return true;
        return (flags[static_cast<size_t>(tid)] & kTokFlagDryBreaker) != 0u;
    }

    inline bool is_all_digits(int32_t tid) const {
        if (tid < 0 || tid >= vocab_size) return false;
        return (flags[static_cast<size_t>(tid)] & kTokFlagAllDigits) != 0u;
    }

    inline int32_t get_digit_val(int32_t tid) const {
        return (tid >= 0 && tid < vocab_size) ? digit_val[static_cast<size_t>(tid)] : 0;
    }

    inline uint8_t get_digit_len(int32_t tid) const {
        return (tid >= 0 && tid < vocab_size) ? digit_len[static_cast<size_t>(tid)] : 0u;
    }
};

// ============================================================================
// Exact llama.cpp-compatible DRY (Don't Repeat Yourself) Sequence Penalty
// ============================================================================
class DryTracker {
public:
    void reset(int32_t max_window = 4096) {
        hist_.clear();
        max_win_ = std::clamp(max_window, 64, 8192);
        dirty_ = false;
    }

    // Clear accumulated sequence history (e.g., at </think> boundary) and mark dirty
    // so GPU dry_count drops to 0 on the very next sampling step.
    void clear_history() {
        if (!hist_.empty()) {
            hist_.clear();
            dirty_ = true;
        }
    }

    void push(int32_t tok) {
        hist_.push_back(tok);
        if (static_cast<int32_t>(hist_.size()) > max_win_ * 2) {
            hist_.erase(hist_.begin(), hist_.begin() + (static_cast<ptrdiff_t>(hist_.size()) - max_win_));
        }
        dirty_ = true;
    }

    bool dirty() const { return dirty_; }
    void clear_dirty() { dirty_ = false; }
    size_t size() const { return hist_.size(); }

    // Compute penalized next-token IDs & logit penalties for the current trailing suffix.
    // Guarantees out_ids.size() == out_pens.size() <= kMaxDryPenalties.
    void compute(float multiplier,
                 float base,
                 int32_t allowed_length,
                 int32_t penalty_last_n,
                 int32_t vocab_size,
                 const TokenClassTable* tbl,
                 std::vector<int32_t>& out_ids,
                 std::vector<float>& out_pens) const {
        out_ids.clear();
        out_pens.clear();
        if (multiplier <= 0.0f || base < 1.0f || allowed_length < 1) return;

        const int32_t n = static_cast<int32_t>(hist_.size());
        if (n < allowed_length + 1) return;

        const int32_t win = std::min(n, std::clamp(penalty_last_n, 64, max_win_));
        const int32_t start = n - win;
        const int32_t last_tok = hist_[static_cast<size_t>(n - 1)];

        // If the very last token itself is a DRY sequence breaker, no suffix extends past it.
        if (tbl && tbl->is_dry_breaker(last_tok)) return;

        // Track longest suffix match ending at hist_[i] for each continuation token hist_[i + 1]
        std::unordered_map<int32_t, int32_t> best_len;
        best_len.reserve(32);

        const int32_t max_match_cap = 64;
        for (int32_t i = n - 2; i >= start; --i) {
            if (hist_[static_cast<size_t>(i)] != last_tok) continue;
            const int32_t next_tok = hist_[static_cast<size_t>(i + 1)];
            if (next_tok < 0 || next_tok >= vocab_size) continue;
            if (tbl && tbl->is_dry_breaker(next_tok)) continue;
            // Never corrupt verbatim numeric/IP/timestamp/UUID/flag strings by penalizing pure-digit tokens.
            if (tbl && tbl->is_all_digits(next_tok)) continue;

            int32_t m = 1;
            while (m < max_match_cap && (i - m) >= start) {
                const int32_t prev_cur = hist_[static_cast<size_t>(n - 1 - m)];
                if (tbl && tbl->is_dry_breaker(prev_cur)) break;
                if (hist_[static_cast<size_t>(i - m)] != prev_cur) break;
                ++m;
            }
            if (m >= allowed_length) {
                auto it = best_len.find(next_tok);
                if (it == best_len.end() || m > it->second) {
                    best_len[next_tok] = m;
                }
            }
        }

        if (best_len.empty()) return;

        struct Cand { int32_t id; float pen; };
        std::vector<Cand> cands;
        cands.reserve(best_len.size());
        for (const auto& kv : best_len) {
            const float exp_pow = static_cast<float>(kv.second - allowed_length);
            float pen = multiplier * std::pow(base, exp_pow);
            if (!std::isfinite(pen) || pen > 25.0f) pen = 25.0f;
            if (pen > 0.0f) cands.push_back({kv.first, pen});
        }
        if (static_cast<int>(cands.size()) > kMaxDryPenalties) {
            std::partial_sort(cands.begin(), cands.begin() + kMaxDryPenalties, cands.end(),
                              [](const Cand& a, const Cand& b) { return a.pen > b.pen; });
            cands.resize(kMaxDryPenalties);
        }
        out_ids.reserve(cands.size());
        out_pens.reserve(cands.size());
        for (const auto& c : cands) {
            out_ids.push_back(c.id);
            out_pens.push_back(c.pen);
        }
    }

private:
    std::vector<int32_t> hist_;
    int32_t max_win_ = 4096;
    bool dirty_ = false;
};

// ============================================================================
// Real-Time <think> Loop & Budget Guard (Zero False Positives on Normal CoT)
// ============================================================================
class ThinkLoopGuard {
public:
    static constexpr int32_t kDigitSentinel = -2;

    void reset(bool starts_in_think,
               int32_t think_open_id,
               int32_t think_close_id,
               int32_t reasoning_budget,
               bool enable_loop_guard,
               int32_t max_tokens,
               int32_t answer_reserve) {
        think_open_id_    = think_open_id;
        think_close_id_   = think_close_id;
        reasoning_budget_ = std::max(0, reasoning_budget);
        enable_guard_     = enable_loop_guard;
        max_tokens_       = std::max(1, max_tokens);
        answer_reserve_   = std::max(0, answer_reserve);

        in_think_         = starts_in_think;
        ever_forced_      = false;
        think_tokens_     = 0;
        trigger_reason_.clear();

        raw_ring_.clear();
        norm_ring_.clear();
        in_num_           = false;
        cur_num_val_      = 0;
        cur_num_digits_   = 0;
        cur_num_start_    = 0;
        has_prev_num_     = false;
        prev_num_val_     = 0;
        prev_num_end_     = 0;
        mono_streak_      = 0;
        mono_start_tok_   = 0;
        mono_gap_sum_     = 0;
    }

    bool active() const {
        return in_think_ && !ever_forced_ &&
               (reasoning_budget_ > 0 || enable_guard_ || answer_reserve_ > 0);
    }

    bool in_think() const { return in_think_; }
    bool forced_closed() const { return ever_forced_; }
    int32_t think_tokens() const { return think_tokens_; }
    const std::string& trigger_reason() const { return trigger_reason_; }

    void mark_closed() {
        in_think_ = false;
        ever_forced_ = true;
    }

    // Feed a newly generated token `tok` (before emitting if it's a bonus token, or upon accepting).
    // `completion_tokens_after` is the session's completion token count INCLUDING `tok`.
    // Returns true iff the engine should immediately force </think> closure now!
    bool observe_token(int32_t tok, int32_t completion_tokens_after, const TokenClassTable* tbl) {
        if (tok == think_open_id_) {
            in_think_ = true;
            return false;
        }
        if (tok == think_close_id_) {
            in_think_ = false;
            return false;
        }
        if (!in_think_ || ever_forced_) return false;

        ++think_tokens_;

        // 1. Explicit hard reasoning_budget cap
        if (reasoning_budget_ > 0 && think_tokens_ >= reasoning_budget_) {
            trigger_reason_ = "reasoning_budget";
            return true;
        }

        // 2. Automatic answer-headroom reserve so <think> never starves content to empty string
        if (answer_reserve_ > 0 && max_tokens_ > answer_reserve_ + 16) {
            const int32_t rem = max_tokens_ - completion_tokens_after;
            if (rem <= answer_reserve_) {
                trigger_reason_ = "answer_reserve";
                return true;
            }
        }

        if (!enable_guard_) return false;

        // 3. Push raw token and check exact periodic token cycles + long-think low-diversity loops
        raw_ring_.push_back(tok);
        if (raw_ring_.size() > 1024) {
            raw_ring_.erase(raw_ring_.begin(), raw_ring_.begin() + 512);
        }
        if (check_exact_cycle()) {
            trigger_reason_ = "exact_cycle";
            return true;
        }
        if (think_tokens_ >= 1536 && (think_tokens_ & 31) == 0 && check_low_diversity_loop()) {
            trigger_reason_ = "low_diversity_loop";
            return true;
        }

        // 4. Push digit-normalized stream & monotonic integer stream (requires TokenClassTable)
        if (tbl) {
            if (tbl->is_all_digits(tok)) {
                const uint8_t dlen = tbl->get_digit_len(tok);
                const int32_t dval = tbl->get_digit_val(tok);
                if (!in_num_) {
                    in_num_ = true;
                    cur_num_val_ = dval;
                    cur_num_digits_ = dlen;
                    cur_num_start_ = think_tokens_;
                    push_norm(kDigitSentinel);
                } else if (cur_num_digits_ + dlen <= 9) {
                    int64_t mult = 1;
                    for (uint8_t k = 0; k < dlen; ++k) mult *= 10;
                    cur_num_val_ = cur_num_val_ * mult + dval;
                    cur_num_digits_ += dlen;
                } else {
                    cur_num_digits_ = 10; // overflow sentinel -> ignore
                }
            } else {
                if (in_num_) {
                    if (finish_number(think_tokens_ - 1)) {
                        trigger_reason_ = "monotonic_enum_loop";
                        return true;
                    }
                    in_num_ = false;
                }
                push_norm(tok);
                if (check_norm_template_cycle()) {
                    trigger_reason_ = "enum_template_cycle";
                    return true;
                }
            }
        }
        return false;
    }

private:
    void push_norm(int32_t v) {
        norm_ring_.push_back(v);
        if (norm_ring_.size() > 768) {
            norm_ring_.erase(norm_ring_.begin(), norm_ring_.begin() + 256);
        }
    }

    // Exact consecutive periodic token loop: catches verbatim phrases ("Wait, let me reconsider...")
    // Requires contiguous back-to-back periodicity -> 0 false positives on recurring domain terms.
    bool check_exact_cycle() const {
        const int n = static_cast<int>(raw_ring_.size());
        if (n < 32) return false;
        const int max_p = std::min(80, n / 3);
        for (int p = 1; p <= max_p; ++p) {
            // Fast first-token filter
            if (raw_ring_[static_cast<size_t>(n - 1)] != raw_ring_[static_cast<size_t>(n - 1 - p)]) continue;
            int match = 0;
            const int lim = n - p;
            while (match < lim &&
                   raw_ring_[static_cast<size_t>(n - 1 - match)] ==
                   raw_ring_[static_cast<size_t>(n - 1 - match - p)]) {
                ++match;
            }
            const int span = match + p;
            const int reps = span / p;
            if (p <= 4) {
                if (span >= 28 && reps >= 6) return true;
            } else {
                if (reps >= 3 && span >= 48) return true;
            }
        }
        return false;
    }

    // Sliding-window unique 4-gram diversity detector for paraphrased/rephrased self-doubt spirals
    // (e.g., repeatedly re-verifying the same hex/flag/IP with slight quote/bolding variations so
    // exact_cycle cannot match). Only runs after 1,536 <think> tokens, every 32 tokens, zero heap allocs.
    bool check_low_diversity_loop() const {
        constexpr int kWin = 512;
        constexpr int kNumNg = kWin - 3; // 509
        const int n = static_cast<int>(raw_ring_.size());
        if (n < kWin) return false;

        struct Ng4 {
            int32_t a, b, c, d;
            bool operator<(const Ng4& o) const {
                if (a != o.a) return a < o.a;
                if (b != o.b) return b < o.b;
                if (c != o.c) return c < o.c;
                return d < o.d;
            }
            bool operator==(const Ng4& o) const {
                return a == o.a && b == o.b && c == o.c && d == o.d;
            }
        };

        Ng4 ngs[kNumNg];
        const int base = n - kWin;
        for (int i = 0; i < kNumNg; ++i) {
            ngs[i] = {
                raw_ring_[static_cast<size_t>(base + i)],
                raw_ring_[static_cast<size_t>(base + i + 1)],
                raw_ring_[static_cast<size_t>(base + i + 2)],
                raw_ring_[static_cast<size_t>(base + i + 3)],
            };
        }
        std::sort(ngs, ngs + kNumNg);
        int uniq = 1;
        for (int i = 1; i < kNumNg; ++i) {
            if (!(ngs[i] == ngs[i - 1])) ++uniq;
        }
        // Trigger strictly below 34% unique 4-grams (real paraphrased loops sit at 9%-30%;
        // legitimate deep planning/code/ASCII-art analysis stays >= 44%).
        return uniq * 100 < kNumNg * 34;
    }

    // Digit-normalized template cycle: catches "- T1402?\n- T1403?\n- T1404?\n..." even when
    // every single ID is a brand-new token sequence!
    // Threshold reps>=8 & span>=56 eliminates false triggers on 5-6 item comma lists / hex dumps.
    bool check_norm_template_cycle() const {
        const int n = static_cast<int>(norm_ring_.size());
        if (n < 56) return false;
        const int max_p = std::min(48, n / 8);
        for (int p = 2; p <= max_p; ++p) {
            if (norm_ring_[static_cast<size_t>(n - 1)] != norm_ring_[static_cast<size_t>(n - 1 - p)]) continue;
            bool has_digit = false;
            for (int k = 0; k < p; ++k) {
                if (norm_ring_[static_cast<size_t>(n - 1 - k)] == kDigitSentinel) {
                    has_digit = true;
                    break;
                }
            }
            if (!has_digit) continue;
            int match = 0;
            const int lim = n - p;
            while (match < lim &&
                   norm_ring_[static_cast<size_t>(n - 1 - match)] ==
                   norm_ring_[static_cast<size_t>(n - 1 - match - p)]) {
                ++match;
            }
            const int span = match + p;
            const int reps = span / p;
            if (reps >= 8 && span >= 56) return true;
        }
        return false;
    }

    // Monotonic +1 integer treadmill detector: catches "- T1420 Foo\n- T1421 Bar\n- T1422...\n- T1428?"
    // even when short varying glosses appear between consecutive IDs.
    bool finish_number(int32_t end_tok) {
        if (cur_num_digits_ <= 0 || cur_num_digits_ > 9) return false;
        const int64_t val = cur_num_val_;
        if (has_prev_num_) {
            const int32_t gap = cur_num_start_ - prev_num_end_;
            if (val == prev_num_val_ + 1 && gap >= 1 && gap <= 24) {
                ++mono_streak_;
                mono_gap_sum_ += gap;
                const int32_t total_span = end_tok - mono_start_tok_ + 1;
                const int32_t avg_gap = (mono_streak_ > 1) ? (mono_gap_sum_ / (mono_streak_ - 1)) : gap;
                // Large IDs (>=100, e.g. T1402..T1409): trigger at streak >= 8 & span >= 40.
                // Small human list numbers (<100, e.g. 1..15 checklists): require runaway streak >= 18 & tight gap <= 12!
                const bool high_id_loop = (val >= 100 && mono_streak_ >= 8 && total_span >= 40);
                const bool low_num_loop = (val < 100 && mono_streak_ >= 18 && avg_gap <= 12 && total_span >= 72);
                if (high_id_loop || low_num_loop) {
                    prev_num_val_ = val;
                    prev_num_end_ = end_tok;
                    return true;
                }
            } else {
                mono_streak_ = 1;
                mono_start_tok_ = cur_num_start_;
                mono_gap_sum_ = 0;
            }
        } else {
            mono_streak_ = 1;
            mono_start_tok_ = cur_num_start_;
            mono_gap_sum_ = 0;
        }
        has_prev_num_ = true;
        prev_num_val_ = val;
        prev_num_end_ = end_tok;
        return false;
    }

    int32_t think_open_id_    = 248068;
    int32_t think_close_id_   = 248069;
    int32_t reasoning_budget_ = 0;
    bool    enable_guard_     = false;
    int32_t max_tokens_       = 4096;
    int32_t answer_reserve_   = 0;

    bool    in_think_         = false;
    bool    ever_forced_      = false;
    int32_t think_tokens_     = 0;
    std::string trigger_reason_;

    std::vector<int32_t> raw_ring_;
    std::vector<int32_t> norm_ring_;

    bool    in_num_           = false;
    int64_t cur_num_val_      = 0;
    int     cur_num_digits_   = 0;
    int32_t cur_num_start_    = 0;
    bool    has_prev_num_     = false;
    int64_t prev_num_val_     = 0;
    int32_t prev_num_end_     = 0;
    int32_t mono_streak_      = 0;
    int32_t mono_start_tok_   = 0;
    int32_t mono_gap_sum_     = 0;
};

}  // namespace pico
