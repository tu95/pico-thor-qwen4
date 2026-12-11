// Unit & False-Positive Test Suite for src/antiloop.hpp (Option 3 Anti-Loop Guardrails)
// Build & run on host:
//   clang++ -std=c++20 -O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined -Isrc tests/test_antiloop.cpp -o /tmp/test_antiloop && /tmp/test_antiloop

#include "antiloop.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <vector>

using namespace pico;

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (cond) { ++g_pass; } \
    else { ++g_fail; std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); } \
} while (0)

// Tiny mock tokenizer mimicking Qwen4 BPE (1-digit-per-token for digits '0'..'9')
struct MockVocab {
    TokenClassTable tbl;
    std::unordered_map<std::string, int32_t> str2id;
    std::vector<std::string> id2str;

    static constexpr int32_t kThinkO = 248068;
    static constexpr int32_t kThinkC = 248069;

    MockVocab() {
        tbl.init(248320);
        // Reserve IDs 10..19 for single ASCII digits '0'..'9'
        for (int d = 0; d <= 9; ++d) {
            std::string s(1, static_cast<char>('0' + d));
            add(10 + d, s, false);
        }
        add(kThinkO, "<think>", true);
        add(kThinkC, "</think>", true);
    }

    int32_t next_id = 100;

    int32_t add(int32_t id, const std::string& s, bool is_sp) {
        str2id[s] = id;
        tbl.classify_token(id, s, is_sp);
        return id;
    }

    int32_t tok(const std::string& s, bool is_sp = false) {
        auto it = str2id.find(s);
        if (it != str2id.end()) return it->second;
        int32_t id = next_id++;
        return add(id, s, is_sp);
    }

    std::vector<int32_t> encode_pieces(const std::vector<std::string>& pieces) {
        std::vector<int32_t> out;
        for (const auto& p : pieces) {
            // Split pure digit strings into single-digit tokens like Qwen4 BPE
            bool all_dig = !p.empty();
            for (char c : p) if (c < '0' || c > '9') all_dig = false;
            if (all_dig && p.size() > 1) {
                for (char c : p) out.push_back(tok(std::string(1, c)));
            } else {
                out.push_back(tok(p));
            }
        }
        return out;
    }
};

static void test_dry_sampler(MockVocab& mv) {
    DryTracker dry;
    dry.reset(256);
    std::vector<int32_t> ids;
    std::vector<float> pens;

    // 1a. Single prior phrase separated by '\n' breaker -> exact 4-token match ("Wait", ",", " let", " me")
    auto seq = mv.encode_pieces({
        "Wait", ",", " let", " me", " reconsider", " that", ".", "\n",
        "Wait", ",", " let", " me"
    });
    for (int32_t t : seq) dry.push(t);
    dry.compute(0.8f, 1.75f, 3, 256, 248320, &mv.tbl, ids, pens);
    CHECK(ids.size() == 1, "DRY should find exactly 1 penalized continuation (' reconsider')");
    CHECK(!ids.empty() && ids[0] == mv.tok(" reconsider"), "DRY penalized token should be ' reconsider'");
    // Match length is 4 ("Wait", ",", " let", " me") -> 0.8 * 1.75^(4-3) = 1.4
    CHECK(!pens.empty() && std::fabs(pens[0] - 1.4f) < 1e-4f, "DRY penalty magnitude should equal 0.8 * 1.75^1 = 1.4");

    // 1b. Two consecutive repeats without breaker -> 11-token match -> exponential growth clamped to 25.0
    dry.reset(256);
    auto seq2 = mv.encode_pieces({
        "Wait", ",", " let", " me", " reconsider", " that", ".",
        "Wait", ",", " let", " me", " reconsider", " that", ".",
        "Wait", ",", " let", " me"
    });
    for (int32_t t : seq2) dry.push(t);
    dry.compute(0.8f, 1.75f, 3, 256, 248320, &mv.tbl, ids, pens);
    CHECK(!pens.empty() && std::fabs(pens[0] - 25.0f) < 1e-4f, "Long consecutive repeat DRY penalty should saturate at 25.0");

    // 2. Multiplier == 0.0 -> zero outputs (bit-exact greedy safety)
    dry.compute(0.0f, 1.75f, 3, 256, 248320, &mv.tbl, ids, pens);
    CHECK(ids.empty() && pens.empty(), "DRY disabled when multiplier=0");

    // 3. Sequence breaker (\n, :, ") isolates JSON / code blocks cleanly
    dry.reset(256);
    auto json_seq = mv.encode_pieces({
        "\"", "key", "\"", ":", " ", "1", "\n",
        "\"", "key", "\"", ":", " ", "2", "\n",
        "\"", "key"
    });
    for (int32_t t : json_seq) dry.push(t);
    dry.compute(0.8f, 1.75f, 2, 256, 248320, &mv.tbl, ids, pens);
    CHECK(ids.empty(), "DRY breakers (quote/colon/newline) should prevent penalizing JSON keys");

    // 4. Sliding window stress test (no OOB / leak under ASan)
    dry.reset(64);
    for (int i = 0; i < 400; ++i) {
        dry.push(1000 + (i % 50));
    }
    dry.compute(0.8f, 1.75f, 3, 64, 248320, &mv.tbl, ids, pens);
    CHECK(ids.size() <= static_cast<size_t>(kMaxDryPenalties), "DRY output capped at kMaxDryPenalties");
}

static void test_exact_cycle(MockVocab& mv) {
    ThinkLoopGuard g;
    g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 4096, 256);

    auto phrase = mv.encode_pieces({
        "Wait", ",", " let", " me", " double", "-", "check", " that", " again", ".", " "
    }); // 11 tokens
    bool tripped = false;
    int comp = 0;
    for (int rep = 0; rep < 6 && !tripped; ++rep) {
        for (int32_t t : phrase) {
            ++comp;
            if (g.observe_token(t, comp, &mv.tbl)) {
                tripped = true;
                break;
            }
        }
    }
    CHECK(tripped, "Exact periodic phrase loop must trigger");
    CHECK(g.trigger_reason() == "exact_cycle", "Reason must be exact_cycle");
    CHECK(comp <= 60, "Exact cycle should trip quickly (<60 tokens)");
}

static void test_ate11_enum_template_loop(MockVocab& mv) {
    ThinkLoopGuard g;
    g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 2048, 256);

    // Exact reproduced Qwen4 failure mode: "- T1402? - T1403? - T1404? ..."
    bool tripped = false;
    int comp = 0;
    for (int id = 1402; id <= 1430 && !tripped; ++id) {
        auto item = mv.encode_pieces({" -", " T", std::to_string(id), "?"});
        for (int32_t t : item) {
            ++comp;
            if (g.observe_token(t, comp, &mv.tbl)) {
                tripped = true;
                break;
            }
        }
    }
    CHECK(tripped, "ate_11 incremental T-ID template loop must trigger");
    CHECK(g.trigger_reason() == "enum_template_cycle" || g.trigger_reason() == "monotonic_enum_loop",
          "Reason must be enum_template_cycle or monotonic_enum_loop");
    CHECK(comp < 100, "ate_11 enum loop should be caught in <100 tokens");
}

static void test_monotonic_enum_with_varying_glosses(MockVocab& mv) {
    ThinkLoopGuard g;
    g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 2048, 256);

    // Varying text between consecutive Mobile ATT&CK IDs so exact template doesn't repeat identically
    const std::vector<std::string> glosses = {
        " Audio Capture", " Network Config?", " Owner Discovery?", " Boot Script?",
        " Call Log?", " Clipboard Data?", " Screen Lock?", " SMS Intercept?",
        " Location Track?", " Device Admin?", " System File?"
    };
    bool tripped = false;
    int comp = 0;
    for (size_t i = 0; i < glosses.size() && !tripped; ++i) {
        auto item = mv.encode_pieces({"\n", "-", " T", std::to_string(1420 + static_cast<int>(i)), glosses[i]});
        for (int32_t t : item) {
            ++comp;
            if (g.observe_token(t, comp, &mv.tbl)) {
                tripped = true;
                break;
            }
        }
    }
    CHECK(tripped, "Monotonic T1420..T1430 enumeration with varying glosses must trigger");
    CHECK(g.trigger_reason() == "monotonic_enum_loop", "Reason must be monotonic_enum_loop");
}

static void test_budget_and_reserve_and_natural_close(MockVocab& mv) {
    // 1. Explicit reasoning_budget
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 128, true, 2048, 256);
        bool tripped = false;
        int at = 0;
        for (int i = 1; i <= 200; ++i) {
            if (g.observe_token(5000 + i, i, &mv.tbl)) {
                tripped = true;
                at = i;
                break;
            }
        }
        CHECK(tripped && at == 128, "reasoning_budget=128 must trigger at exact token 128");
        CHECK(g.trigger_reason() == "reasoning_budget", "Reason must be reasoning_budget");
    }

    // 2. Auto answer_reserve (simulates rambling ate_12 with non-repeating tokens!)
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 2048, 256);
        bool tripped = false;
        int at = 0;
        for (int i = 1; i <= 2048; ++i) {
            if (g.observe_token(10000 + i, i, &mv.tbl)) {
                tripped = true;
                at = i;
                break;
            }
        }
        CHECK(tripped && at == 2048 - 256, "answer_reserve must trigger leaving 256 tokens for final answer");
        CHECK(g.trigger_reason() == "answer_reserve", "Reason must be answer_reserve");
    }

    // 3. Natural </think> disables guard completely (even if final answer repeats!)
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 64, true, 512, 64);
        CHECK(!g.observe_token(mv.tok("Okay"), 1, &mv.tbl), "normal token");
        CHECK(!g.observe_token(MockVocab::kThinkC, 2, &mv.tbl), "natural </think>");
        CHECK(!g.in_think(), "in_think must be false after </think>");
        bool tripped_after = false;
        for (int i = 3; i <= 300; ++i) {
            if (g.observe_token(mv.tok("repeat"), i, &mv.tbl)) tripped_after = true;
        }
        CHECK(!tripped_after, "Guard must never trigger after </think> closes");
    }
}

static void test_zero_false_positives(MockVocab& mv) {
    // 1. Recurring domain term ("Screen Capture") across distinct paragraphs
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 4096, 256);
        bool tripped = false;
        int comp = 0;
        for (int p = 0; p < 8; ++p) {
            auto para = mv.encode_pieces({
                "Paragraph", std::to_string(p * 10 + 1), " analyzes", " how", " the", " implant",
                " performs", " Screen", " Capture", " via", " method", " alpha_" + std::to_string(p),
                " and", " writes", " encrypted", " buffer", " to", " path_" + std::to_string(p), "."
            });
            for (int32_t t : para) {
                ++comp;
                if (g.observe_token(t, comp, &mv.tbl)) tripped = true;
            }
        }
        CHECK(!tripped, "Recurring domain term 'Screen Capture' across paragraphs must NOT trigger");
    }

    // 2. Short array literal [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 4096, 256);
        auto arr = mv.encode_pieces({
            "[", "0", ",", "1", ",", "2", ",", "3", ",", "4", ",",
            "5", ",", "6", ",", "7", ",", "8", ",", "9", ",", "10", "]"
        });
        bool tripped = false;
        int comp = 0;
        for (int32_t t : arr) {
            ++comp;
            if (g.observe_token(t, comp, &mv.tbl)) tripped = true;
        }
        CHECK(!tripped, "Short integer array [0..10] must NOT trigger");
    }

    // 3. Normal 12-step numbered technical reasoning essay (30 tokens per step)
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 4096, 256);
        bool tripped = false;
        int comp = 0;
        for (int step = 1; step <= 12; ++step) {
            std::vector<std::string> toks = {"\n", std::to_string(step), "."};
            for (int w = 0; w < 28; ++w) {
                toks.push_back("word_" + std::to_string(step) + "_" + std::to_string(w));
            }
            for (int32_t t : mv.encode_pieces(toks)) {
                ++comp;
                if (g.observe_token(t, comp, &mv.tbl)) tripped = true;
            }
        }
        CHECK(!tripped, "Normal 12-step technical essay must NOT trigger");
    }

    // 4. Concise 12-point numbered outline (10 tokens/item — real-world checklist false-positive guard)
    {
        ThinkLoopGuard g;
        g.reset(true, MockVocab::kThinkO, MockVocab::kThinkC, 0, true, 4096, 256);
        bool tripped = false;
        int comp = 0;
        for (int step = 1; step <= 12; ++step) {
            std::vector<std::string> toks = {"\n", std::to_string(step), ".", " Check"};
            for (int w = 0; w < 7; ++w) {
                toks.push_back("item_" + std::to_string(step) + "_" + std::to_string(w));
            }
            for (int32_t t : mv.encode_pieces(toks)) {
                ++comp;
                if (g.observe_token(t, comp, &mv.tbl)) tripped = true;
            }
        }
        CHECK(!tripped, "Concise 12-point numbered checklist (1..12) must NOT trigger");
    }
}

int main() {
    MockVocab mv;
    test_dry_sampler(mv);
    test_exact_cycle(mv);
    test_ate11_enum_template_loop(mv);
    test_monotonic_enum_with_varying_glosses(mv);
    test_budget_and_reserve_and_natural_close(mv);
    test_zero_false_positives(mv);

    std::printf("test_antiloop: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
