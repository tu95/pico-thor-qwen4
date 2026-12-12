#pragma once
// pico-thor-qwen4 Inference Engine: continuous batching (up to 8 slots, up to 262K ctx),
// direct HF safetensors, exact GDN/QSA/PLE/HC4/NVFP4 MoE, and overlapped DFlash2 speculation!

#include "common.cuh"
#include "antiloop.hpp"
#include "weights.cuh"
#include "kv_l2_cache.cuh"
#include "kernels/dense.cuh"
#include "kernels/hc4.cuh"
#include "kernels/ple.cuh"
#include "kernels/gdn.cuh"
#include "kernels/qsa.cuh"
#include "kernels/moe_nvfp4.cuh"
#include "kernels/dflash2.cuh"
#include "kernels/vision.cuh"

#include <chrono>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace pico {

struct EngineConfig {
    std::string target_dir;
    std::string dflash2_dir;            // empty to disable DFlash2
    std::string lora_dir;               // optional abliteration LoRA dir/file
    DenseDType dense_dtype = DenseDType::BF16;
    KvDType    kv_dtype    = KvDType::FP8;
    int        max_slots   = 4;
    int        max_context = 262144;
    bool       enable_dflash = true;
    bool       enable_vision = true;
    double     kv_ram_cache_gb   = 0.0;  // Optional L2 compact GPU-RAM prefix cache in GiB (0 = disabled by default!)
    int        kv_ram_min_tokens = 4096; // Minimum checkpoint tokens eligible for L2-RAM offload
};

struct VisionImageInput {
    int32_t  token_offset = 0;         // index in prompt_ids of first <|image_pad|> token
    int32_t  grid_t       = 1;         // temporal patch grid (1 for still images)
    int32_t  grid_h       = 0;         // spatial patch grid H (even, multiple of kVisSpatialMerge)
    int32_t  grid_w       = 0;         // spatial patch grid W (even, multiple of kVisSpatialMerge)
    uint64_t content_hash = 0;         // 64-bit content hash over (grid_t, grid_h, grid_w, patches_bf16)
    std::vector<uint16_t> patches_bf16; // [grid_t * grid_h * grid_w * kVisPatchDim] raw BF16 patches

    int num_patches() const { return grid_t * grid_h * grid_w; }
    int num_merged_tokens() const {
        return grid_t * (grid_h / kVisSpatialMerge) * (grid_w / kVisSpatialMerge);
    }
};

struct CachedImageTag {
    int32_t  token_offset = 0;
    int32_t  num_tokens   = 0;
    uint64_t hash         = 0;
};

// Compute Qwen4-VL 3D M-RoPE positions [3, prompt_len] (T, H, W planes) and decode rope_delta = (max_pos + 1) - prompt_len.
// Matches HuggingFace Qwen3VLModel.get_rope_index bit-for-bit.
void build_qwen4_mrope_positions(int prompt_len,
                                 const std::vector<VisionImageInput>& images,
                                 std::vector<int32_t>& out_pos3,
                                 int32_t& out_mrope_delta);

struct SamplingParams {
    float temperature = 0.0f;           // 0.0 = exact greedy
    float top_p       = 0.95f;
    int   top_k       = 20;
    int   max_tokens  = 512;
    uint64_t seed     = 42;
    float presence_penalty   = 0.0f;    // OpenAI standard (completion tokens)
    float frequency_penalty  = 0.0f;    // OpenAI standard (completion tokens)
    float repetition_penalty = 1.0f;    // HF/vLLM standard (>1.0 discourages prompt+completion repeats)
    // Option 3 zero-precision-loss anti-loop guardrails (all OFF by default for T=0 bit-exact parity)
    float dry_multiplier       = 0.0f;  // llama.cpp DRY multiplier (0.0 = disabled)
    float dry_base             = 1.75f; // DRY exponential base
    int   dry_allowed_length   = 3;     // minimum matching suffix length before penalizing
    int   dry_penalty_last_n   = 4096;  // DRY sliding lookback window
    int   reasoning_budget     = 0;     // hard <think> token cap (0 = unlimited)
    bool  think_loop_guard     = false; // real-time <think> cycle & monotonic-enum breaker
    int   think_answer_reserve = 0;     // reserve final N tokens of max_tokens for post-</think> answer (0 = disabled)
    std::vector<int32_t> stop_token_ids = {kImEndTokenId, kEosTokenId};

    bool has_dry() const {
        return dry_multiplier > 0.0f && dry_base >= 1.0f && dry_allowed_length >= 1;
    }
    bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f || repetition_penalty != 1.0f || has_dry();
    }
};

struct GenerateStats {
    int prompt_tokens = 0;
    int cached_tokens = 0;
    int completion_tokens = 0;
    int verify_steps = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::string finish_reason = "length"; // "stop" | "length" | "cancelled" | "error"
    std::string think_loop_trigger;       // empty unless ThinkLoopGuard/budget forced </think> closure
    int think_tokens_forced_at = 0;
};

constexpr int kSlotTipCkpts    = 2; // Full state + DFlash2 KV ring (71.6 MiB each)
constexpr int kSlotAnchorCkpts = 4; // Full state without DFlash2 ring (61.6 MiB each)
constexpr int kSlotTotalCkpts  = kSlotTipCkpts + kSlotAnchorCkpts;

struct PrefixCheckpoint {
    int      pos = 0;             // 0 = invalid/empty
    int32_t  prev_tokens[2] = {kEosTokenId, kEosTokenId};
    int32_t  mrope_delta = 0;     // M-RoPE decode offset at this checkpoint (0 for pure text)
    bool     has_df_ring = false; // true for Tip slots (allocated with df_k_ring/df_v_ring)
    bool     df_ring_populated = false;
    bool     is_sticky_sys = false; // true for protected ChatML system-boundary Tip
    int      df_valid_from = 0;   // earliest valid position in df_ring when df_ring_populated
    uint64_t lru_seq = 0;

    GpuBuf gdn_S;        // [30, 32, 128, 128] FP32 = 60 MiB
    GpuBuf gdn_conv;     // [30, 3, 8192] BF16      = 1.41 MiB
    GpuBuf ple_conv;     // [9, 8192] BF16          = 144 KiB
    GpuBuf qsa_idx_tail; // [10, 4, 128] BF16       = 10 KiB
    GpuBuf df_k_ring;    // [5, kDfRingCap, 2, 128] BF16 (only allocated if has_df_ring)
    GpuBuf df_v_ring;    // [5, kDfRingCap, 2, 128] BF16 (only allocated if has_df_ring)
};

struct SlotState {
    int  slot_id = 0;
    bool in_use = false;
    int  seq_len = 0;
    int  gdn_pending = 0; // deferred GDN S_state steps pending in Engine::gdn_traces_[slot_id]
    int32_t pending_token = -1;
    int32_t prev_tokens[2] = {kEosTokenId, kEosTokenId}; // last 2 committed tokens for PLE n-gram
    int32_t mrope_delta = 0;                             // Qwen4-VL M-RoPE offset for decode/verify (0 for pure text)

    // GPU persistent state for this slot
    GpuBuf gdn_S;           // [30, 32, 128, 128] FP32 = 60 MiB
    GpuBuf gdn_conv;        // [30, 3, 8192] BF16 = 1.41 MiB
    GpuBuf ple_conv;        // [9, 8192] BF16 = 144 KiB
    GpuBuf qsa_kv_pool;     // 10 QSA layers KV + Indexer compressed K + tails
    QsaLayerCache qsa_cache[kQsaLayers];

    GpuBuf df_k_ring;       // [5, kDfRingCap, 2, 128] BF16 = 5.04 MiB
    GpuBuf df_v_ring;       // [5, kDfRingCap, 2, 128] BF16 = 5.04 MiB
    DFlash2KvRing df_ring;
    GpuBuf df_cand;         // [kDfDrafts * kDfSelTopK] I32 = 448 B (persistent GPU draft cands)
    GpuBuf df_qrows;        // [kDfDrafts * kDfSelTopK] FP32 = 448 B (persistent GPU draft q_rows)
    GpuBuf pen_ids;         // [kMaxPenaltyToks] I32 = 16 KiB (per-slot GPU penalty token IDs)
    GpuBuf pen_freqs;       // [kMaxPenaltyToks] I32 = 16 KiB (per-slot GPU penalty token freqs)
    GpuBuf dry_ids;         // [kMaxDryPenalties] I32 = 512 B (per-slot GPU DRY token IDs)
    GpuBuf dry_penalties;   // [kMaxDryPenalties] FP32 = 512 B (per-slot GPU DRY penalties)

    // In-slot bit-exact prefix cache metadata & GPU checkpoints
    std::vector<int32_t>        cached_tokens;
    std::vector<CachedImageTag> cached_images;
    uint64_t                    last_used_seq = 0;
    uint32_t                    reuse_hits = 0;
    PrefixCheckpoint            ckpts[kSlotTotalCkpts];

    void reset(cudaStream_t st);
    void clear_prefix_cache();
};

class Engine {
public:
    Engine() = default;
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    bool init(const EngineConfig& cfg, std::string& err);

    // Run a single complete generation on slot `slot_id` (0..max_slots-1), streaming tokens via callback.
    // Callback returns false to abort early (e.g. client disconnect).
    GenerateStats generate_one(int slot_id,
                               const std::vector<int32_t>& prompt_ids,
                               const SamplingParams& params,
                               const std::function<bool(int32_t)>& on_token);

    // Run a batch of up to max_slots concurrent requests using true batched continuous scheduling!
    struct BatchReq {
        std::vector<int32_t> prompt_ids;
        SamplingParams params;
        std::function<bool(int32_t)> on_token;
        GenerateStats stats;
    };
    void run_concurrent_batch(std::vector<BatchReq>& reqs);

    // Non-blocking Continuous Batching Session API (used by both run_concurrent_batch & Unix daemon!)
    struct ActiveSession {
        int slot_id = -1;
        std::vector<int32_t> prompt_ids;
        int prefill_off = 0;
        SamplingParams params;
        uint64_t rng = 42;
        std::function<bool(int32_t)> on_token;
        GenerateStats stats;
        std::chrono::steady_clock::time_point t_pf0{};
        std::chrono::steady_clock::time_point t_dec0{};

        enum class Phase { PREFILL, DECODE, DONE } phase = Phase::PREFILL;

        // Per-session DFlash2 / DDTree draft state
        bool    has_draft  = false;
        int     draft_len  = 0;     // drafted token count in h_draft (0, 3, 5, or 7)
        float   ema_al     = 3.5f;  // EMA accepted+bonus tokens/step (adaptive causal blk)
        int     blk1_steps = 0;     // consecutive pure blk=1 steps (for periodic blk=4 probe)
        int32_t h_draft[kDfDrafts] = {};
        int32_t h_cand[kDfDrafts * kDfSelTopK] = {};
        float   h_qrows[kDfDrafts * kDfSelTopK] = {};
        bool    has_tree   = false;
        int     tree_N     = 0;     // DDTree node count (4, 6, 8, 10, 12, or 16)
        DfTreePack h_tree  = {};

        // Background PLE prefetch metadata & system-boundary Tip tracking
        int  sys_end_pos = 0;         // exact ChatML system-prompt end boundary (0 if none)
        int  df_ring_valid_from = -1; // earliest contiguous token in slot.df_ring (-1 if invalid)
        std::thread ple_th;
        int  ple_buf = 0;
        int  ple_chunk_len = 0;
        bool ple_ready = false;

        // Per-session penalty & Option 3 anti-loop state (zero overhead when disabled)
        std::unordered_map<int32_t, int32_t> pen_freq_map;
        std::vector<int32_t> h_pen_ids;
        std::vector<int32_t> h_pen_freqs;
        bool pen_dirty = false;
        DryTracker           dry_tracker;
        std::vector<int32_t> h_dry_ids;
        std::vector<float>   h_dry_pens;
        ThinkLoopGuard       think_guard;

        // Per-session multimodal vision inputs & transient prefill-only GPU buffers
        // (encoded_images & d_mrope_pos3 are freed immediately once prefill finishes -> 0 decode VRAM!)
        std::vector<VisionImageInput> images;
        int32_t                       prompt_mrope_delta = 0;
        std::vector<GpuBuf>           encoded_images;
        GpuBuf                        d_mrope_pos3;

        void release_vision_prefill_buffers() {
            encoded_images.clear();
            d_mrope_pos3.free();
            for (auto& img : images) {
                img.patches_bf16.clear();
                img.patches_bf16.shrink_to_fit();
            }
        }

        void init_penalties() {
            pen_freq_map.clear();
            h_pen_ids.clear();
            h_pen_freqs.clear();
            pen_dirty = false;
            dry_tracker.reset(params.dry_penalty_last_n);
            h_dry_ids.clear();
            h_dry_pens.clear();
            const bool starts_in_think = (!prompt_ids.empty() && prompt_ids.back() == kThinkOpenTokenId);
            think_guard.reset(starts_in_think, kThinkOpenTokenId, kThinkCloseTokenId,
                              params.reasoning_budget, params.think_loop_guard,
                              params.max_tokens, params.think_answer_reserve);
            if (params.repetition_penalty != 1.0f && !prompt_ids.empty()) {
                const int L = (int)prompt_ids.size();
                const int start = std::max(0, L - 2048);
                for (int i = start; i < L; ++i) {
                    int32_t t = prompt_ids[i];
                    if (t >= 0 && t < kVocab && (int)pen_freq_map.size() < kMaxPenaltyToks) {
                        pen_freq_map.emplace(t, -1); // -1 = seen in prompt only (triggers rep_pen, not pres/freq)
                    }
                }
                pen_dirty = !pen_freq_map.empty();
            }
        }
        void record_pen_token(int32_t tok) {
            if (tok < 0 || tok >= kVocab) return;
            // Reset thinking-phase penalties at </think> boundary so <think> tokens NEVER
            // suppress or corrupt verbatim IP/UUID/flag/code copying in tool calls or final answers!
            if (tok == kThinkCloseTokenId) {
                if (params.has_dry()) {
                    dry_tracker.clear_history();
                    h_dry_ids.clear();
                    h_dry_pens.clear();
                }
                if (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f) {
                    if (params.repetition_penalty == 1.0f) {
                        pen_freq_map.clear();
                    } else {
                        for (auto it = pen_freq_map.begin(); it != pen_freq_map.end(); ) {
                            if (it->second > 0) it = pen_freq_map.erase(it);
                            else ++it;
                        }
                    }
                    pen_dirty = true;
                }
                return;
            }
            if (params.presence_penalty != 0.0f || params.frequency_penalty != 0.0f || params.repetition_penalty != 1.0f) {
                auto it = pen_freq_map.find(tok);
                if (it != pen_freq_map.end()) {
                    it->second = (it->second < 0) ? 1 : (it->second + 1);
                } else if ((int)pen_freq_map.size() < kMaxPenaltyToks) {
                    pen_freq_map.emplace(tok, 1);
                }
                pen_dirty = true;
            }
            if (params.has_dry()) {
                dry_tracker.push(tok);
            }
        }

        ActiveSession() = default;
        ~ActiveSession() { if (ple_th.joinable()) ple_th.join(); }
        ActiveSession(const ActiveSession&) = delete;
        ActiveSession& operator=(const ActiveSession&) = delete;
    };

    int  alloc_slot();
    int  alloc_slot_for_prompt(const std::vector<int32_t>& prompt_ids,
                               const std::vector<VisionImageInput>* images = nullptr);
    void free_slot(int slot_id);
    void clear_all_prefix_caches();
    void start_session(ActiveSession& s, int slot_id, bool allow_prefix_cache = true);
    void cancel_session(ActiveSession& s);
    void step_prefill_chunk(ActiveSession& s, bool allow_ple_prefetch, bool other_decoding);
    void step_decode_batch(std::vector<ActiveSession*>& dec_sessions);
    // Unified variable-length packed forward for mixed Prefill+Decode OR multi-Prefill bursts!
    // Returns total prefill tokens processed in this step (0 if pure decode).
    int  step_mixed_batch(std::vector<ActiveSession*>& prefills, std::vector<ActiveSession*>& decs);
    void flush_pending_commits();

    // Built-in Thor sm_110a GPU kernel, prefix-cache, mixed-agent & parity self-tests!
    bool run_kernel_selftests();
    bool run_prefix_cache_selftest();
    bool run_mixed_agent_selftest();
    bool run_ddtree_audit(const std::vector<int32_t>& prompt_ids);
    void run_profile(int prefill_len);

    void set_dflash_enabled(bool en) { cfg_.enable_dflash = en; }
    void set_token_class_table(const TokenClassTable* tbl) { tok_class_tbl_ = tbl; }
    const TokenClassTable* token_class_table() const { return tok_class_tbl_; }
    const EngineConfig& config() const { return cfg_; }
    const ModelWeights& weights() const { return weights_; }
    KvL2Stats l2_cache_stats() const { return l2_cache_.stats(); }

private:
    // Forward a contiguous span of tokens [0..T-1] for `slot` at `pos_start`.
    // If preloaded_ple_host != nullptr: uses pre-fetched PLE BF16 embeddings directly (0ms disk stall!).
    void forward_target(SlotState& slot,
                        const int32_t* h_tokens,
                        int T,
                        int pos_start,
                        bool update_state,
                        bool capture_aux,
                        bool compute_logits,
                        bool logits_last_only,
                        const uint16_t* preloaded_ple_host = nullptr,
                        const ActiveSession* vis_sess = nullptr,
                        const std::function<void()>& after_ple_cb = nullptr,
                        const std::function<void()>& before_ple_cb = nullptr,
                        int aux_start = 0);

    // Batched multi-slot target forward for B concurrent slots (blk=8 verify or blk=1 decode)!
    void forward_target_batch(int B,
                              const int* slot_ids,
                              const int* pos_starts,
                              const int32_t* h_tokens_flat,
                              int blk,
                              bool update_state,
                              bool capture_aux,
                              bool run_argmax);

    // Pure GPU forward body (assumes ws_token_ids_ & ws_ple_emb_ already uploaded);
    // used directly inside static CUDA Graph capture for DECODE_T1 and VERIFY_T8!
    void forward_target_gpu_body(SlotState& slot,
                                 int T,
                                 int pos_start,
                                 bool update_state,
                                 bool capture_aux,
                                 bool compute_logits,
                                 bool logits_last_only,
                                 const int32_t* d_pos_start,
                                 bool run_argmax,
                                 const int32_t* d_rope_delta = nullptr,
                                 bool defer_gdn = false,
                                 const int32_t* d_gdn_pending = nullptr);

    // Static-CUDA-Graph split batched target & DFlash2 & commit helpers (B = 1..8, any slot permutation!)
    void fill_batch_meta_pointers(BatchStepMeta& m, int B, const int* slot_ids,
                                  bool is_tree = false, int tree_N = 0) const;
    void flush_gdn_deferred(SlotState& slot, cudaStream_t stream);
    void forward_target_batch_l0_body(int B, int blk, bool update_state, bool defer_gdn = false, bool is_tree = false);
    void forward_target_batch_l1_39_body(int B, int blk, bool update_state, bool capture_aux, bool all_greedy, bool defer_gdn = false, bool is_tree = false);
    struct VarlenPfSpec {
        int                   slot_id = -1;
        int                   tok_off = 0;       // offset in packed [T_tot]
        int                   len = 0;           // tokens in this chunk
        int                   pos_start = 0;     // sequence position of first token
        const int32_t*        h_tokens = nullptr;// [len]
        bool                  is_last = false;
        bool                  need_aux = false;
        int                   aux_sub_beg = 0;   // local offset in [0..len) where aux capture begins
        int                   aux_out_off = 0;   // row offset in ws_aux_concat_
        int                   logit_row = -1;    // row index in ws_logits_f32_ (if is_last)
        const ActiveSession*  vis_sess = nullptr;
        const uint16_t*       preloaded_ple_host = nullptr;
    };
    void forward_target_varlen(int B_dec, int blk_dec,
                               const int* dec_slot_ids,
                               const int32_t* h_dec_tokens_flat,
                               const int8_t (*dec_tree_parents)[16], // nullptr if !dec_is_tree
                               bool dec_update_state,
                               bool dec_is_tree,
                               bool dec_all_greedy,
                               const VarlenPfSpec* pf_specs, int n_pf,
                               int T_tot,
                               const std::function<void()>& before_ple_cb = nullptr,
                               const std::function<void()>& after_ple_cb = nullptr);
    void launch_target_batch_graph(int B, const int* slot_ids, const int32_t* h_tokens_flat,
                                   int blk, bool update_state, bool all_greedy);
    void launch_target_tree_batch_graph(int B, const int* slot_ids, const int32_t* h_tokens_flat,
                                        int tree_N, bool all_greedy);
    void launch_df2_draft_batch_graph(int B, int blk);
    void launch_df2_tree_batch_graph(int B, int tree_N);
    void commit_verify_states_batch_meta(int B, const int* slot_ids, const int* pos_starts,
                                         const int* n_commits, int verify_blk, cudaStream_t stream,
                                         bool is_tree = false,
                                         const uint8_t commit_paths[][kDfBlock] = nullptr);

    void launch_verify8_graph(int slot_id, const int32_t* verify_ids, int pos_verify, bool greedy);
    void launch_decode1_graph(int slot_id, int32_t tok, int pos, bool greedy);
    void launch_df2_draft_graph(int slot_id, int32_t anchor, int pos_anchor,
                                bool greedy, float temperature, const float h_uniforms[kDfDrafts]);

    void commit_verify_states(SlotState& slot, int pos_start, int n_commit, cudaStream_t stream, int batch_idx = 0);

    int  find_best_checkpoint(const SlotState& slot,
                              const std::vector<int32_t>& prompt_ids,
                              const std::vector<VisionImageInput>* images = nullptr) const;
    int  slot_max_ckpt_pos(const SlotState& slot) const;
    void save_checkpoint(SlotState& slot, int ckpt_idx, int pos, bool save_df_ring, int df_valid_from,
                         bool is_sticky_sys = false);
    void restore_checkpoint(SlotState& slot, int ckpt_idx, bool restore_df_ring);
    void clone_checkpoint_from_slot(SlotState& dst, const SlotState& src, int ckpt_idx, bool restore_df_ring);
    int  pick_tip_ckpt_slot(const SlotState& slot, int new_pos = 0, bool is_sticky_sys = false) const;
    int  pick_anchor_ckpt_slot(const SlotState& slot, int new_pos) const;
    void join_bg_ple();
    void join_dec_ple();

    int32_t sample_one_from_logits(float* d_logits_row, const SamplingParams& p, uint64_t& rng_state,
                                   ActiveSession* sess = nullptr);
    void sync_session_penalties(ActiveSession& s, int batch_lane);
    void clear_batch_penalties(int B);

    EngineConfig cfg_;
    ModelWeights weights_;
    KvL2Cache    l2_cache_;
    int          slot_tip_ckpts_    = kSlotTipCkpts;
    int          slot_anchor_ckpts_ = kSlotAnchorCkpts;
    int          slot_total_ckpts_  = kSlotTotalCkpts;
    int          aux_cap_rows_      = kDfWindow;
    uint64_t     cache_lru_clock_ = 1;

    cublasHandle_t cublas_main_ = nullptr;
    cudaStream_t   stream_main_ = nullptr;
    cudaStream_t   stream_commit_ = nullptr;
    cudaEvent_t    ev_commit_done_ = nullptr;
    cudaEvent_t    ev_ple_h2d_ = nullptr;
    bool           ple_h2d_pending_ = false;
    bool           commit_pending_ = false;

    std::vector<SlotState> slots_;

    // Static CUDA Graphs per slot (legacy solo [slot][greedy])
    cudaGraphExec_t graph_verify8_[kMaxSlots][2]   = {};
    cudaGraphExec_t graph_decode1_[kMaxSlots][2]   = {};
    cudaGraphExec_t graph_decode1_defer_[kMaxSlots][2] = {};
    cudaGraphExec_t graph_df2_draft_[kMaxSlots][2] = {};
    GpuBuf          d_step_meta_;
    StepMeta*       h_step_meta_ = nullptr;

    // Unified Split Static CUDA Graphs for B = 1..kMaxSlots across ANY slot permutation!
    // blk_idx: 0->blk=1, 1->blk=4, 2->blk=6, 3->blk=8; draft_idx: 0->blk=4, 1->blk=6, 2->blk=8
    // ui: 0=!update_state, 1=update_state(write S), 2=update_state(defer S writeback, blk=1 only)
    cudaGraphExec_t graph_fwd_l0_[kMaxSlots][4][3]        = {}; // [B-1][blk_idx][ui]
    cudaGraphExec_t graph_fwd_l1_39_[kMaxSlots][4][3][2]  = {}; // [B-1][blk_idx][ui][all_greedy]
    cudaGraphExec_t graph_df2_batch_[kMaxSlots][3]        = {}; // [B-1][draft_idx]
    cudaGraphExec_t graph_commit_batch_[kMaxSlots][3]     = {}; // [B-1][draft_idx]

    // DDTree static CUDA Graphs for B = 1..kMaxSlots, tree_idx in 0..5 -> N in {4, 6, 8, 10, 12, 16} (B*N <= 64)
    cudaGraphExec_t graph_tree_fwd_l0_[kMaxSlots][6]      = {}; // [B-1][tree_idx]
    cudaGraphExec_t graph_tree_fwd_l1_39_[kMaxSlots][6][2]= {}; // [B-1][tree_idx][all_greedy]
    cudaGraphExec_t graph_tree_df2_[kMaxSlots][6]         = {}; // [B-1][tree_idx]
    cudaGraphExec_t graph_tree_commit_[kMaxSlots][6]      = {}; // [B-1][tree_idx]
    GpuBuf          d_batch_meta_;       // stream_main_ metadata (verify / decode1 / draft)
    BatchStepMeta*  h_batch_meta_ = nullptr;
    GpuBuf          d_commit_meta_;      // stream_commit_ metadata (zero cross-stream race!)
    BatchStepMeta*  h_commit_meta_ = nullptr;
    GpuBuf          ws_verify_res_;      // [kMaxSlots] VerifyResult
    VerifyResult*   h_verify_res_ = nullptr;

    // Non-owning typed view into a pooled GPU workspace (no cudaFree in destructor!)
    struct GpuView {
        void*  ptr   = nullptr;
        size_t bytes = 0;
        template<typename T> T* as() const { return static_cast<T*>(ptr); }
    };

    // Shared execution scratchpads (sized for kMaxChunk = 20480 with strict non-overlapping aliasing!)
    GpuBuf  ws_hyper_;          // [kMaxChunk, 8192] BF16 (320 MiB)
    GpuBuf  ws_stage_pool_;     // 650 MiB pooled across mutually-exclusive HC4 / GDN / QSA stages
    GpuView ws_hc_xn_;          // alias in ws_stage_pool_: [kMaxChunk, 8192] BF16
    GpuView ws_hc_down_;        // alias in ws_stage_pool_: [kMaxChunk, 256]  BF16
    GpuView ws_hc_up_;          // alias in ws_stage_pool_: [kMaxChunk, 8192] BF16
    GpuBuf  ws_mixed_;          // [kMaxChunk, 2048] BF16 (80 MiB)
    GpuBuf  ws_block_out_;      // [kMaxChunk, 2048] BF16 (80 MiB)
    GpuBuf  ws_inject_w_;       // [kMaxChunk, 4]    FP32
    GpuBuf  ws_ple_emb_;        // [kMaxChunk, 2048] BF16 (80 MiB)
    GpuView ws_ple_key_;        // alias in ws_shared_big_: [kMaxChunk, 8192] BF16
    GpuView ws_ple_val_;        // alias in ws_shared_big_: [kMaxChunk, 2048] BF16
    GpuView ws_ple_gated_;      // alias in ws_shared_big_: [kMaxChunk, 8192] BF16
    GpuView ws_ple_gnorm_pf_;   // alias in ws_shared_big_: [kMaxChunk, 8192] BF16 (update_state=true)
    GpuBuf  ws_ple_gnorm_;      // [kMaxSlots * kDfBlock, 8192] BF16 (1 MiB, verify-only live across layers 1..39!)
    GpuView ws_gdn_qkv_raw_;    // alias in ws_stage_pool_: [kMaxChunk, 8192] BF16
    GpuBuf  ws_gdn_qkv_act_;    // [16 * 64, 8192] BF16 (16 MiB, single macro-tile / small-T)
    GpuView ws_gdn_z_;          // alias in ws_stage_pool_: [kMaxChunk, 4096] BF16
    GpuView ws_gdn_a_;          // alias in ws_stage_pool_: [kMaxChunk, 32]   FP32
    GpuView ws_gdn_b_;          // alias in ws_stage_pool_: [kMaxChunk, 32]   FP32
    GpuView ws_gdn_outv_;       // alias in ws_stage_pool_: [kMaxChunk, 4096] BF16
    GpuBuf  ws_gdn_out_sc_;     // [2 * align64(kMaxChunk)] FP32 (160 KiB, out_tok_sc + d_tok_amax_all live into HC4!)
    GpuView ws_qsa_qgate_;      // alias in ws_stage_pool_: [kMaxChunk, 8192] BF16
    GpuView ws_qsa_k_;          // alias in ws_stage_pool_: [kMaxChunk, 512]  BF16
    GpuView ws_qsa_v_;          // alias in ws_stage_pool_: [kMaxChunk, 512]  BF16
    GpuView ws_qsa_iqk_;        // alias in ws_stage_pool_: [kMaxChunk, 640]  BF16
    GpuView ws_qsa_attn_;       // alias in ws_stage_pool_: [kMaxChunk, 4096] BF16
    GpuBuf  ws_shared_big_;     // kSharedBigBytes (1088 MiB) shared across PLE / MoE Mode 9 / GDN WY / QSA
    GpuView ws_qsa_topk_;       // alias in ws_stage_pool_: [kMaxChunk, 512]  I32
    GpuBuf  ws_qsa_split_o_;    // [8 * 16 * 8 * 256] FP32
    GpuBuf  ws_qsa_split_ml_;   // [8 * 16 * 8 * 2]   FP32
    GpuBuf  ws_moe_slab_;       // MoeWorkspace
    MoeWorkspace moe_ws_;
    GpuBuf  ws_fp8_dequant_;    // kFp8ScratchBytes (448 MiB) for FP8 prefill GEMM/out_v
    GpuBuf  ws_aux_concat_;     // [kDfWindow, 10240] BF16 (40 MiB, allocated ONLY when DFlash2 loaded!)
    GpuBuf  ws_logits_f32_;     // [8, 248320] FP32
    GpuBuf  ws_token_ids_;      // [kMaxChunk] I32
    GpuBuf  ws_argmax_out_;     // [8] I32

    // Verify traces for 30 GDN layers (64 contiguous rows/layer: linear/deferred slot s uses [s*8..s*8+7],
    // DDTree verify batch lane b uses [b*N..b*N+N-1] with B*N <= 64 -> 0 extra VRAM!)
    GpuBuf ws_gdn_traces_;
    GdnVerifyTrace gdn_traces_[kMaxSlots][kGdnLayers];
    GdnVerifyTrace gdn_layer_trace_base_[kGdnLayers];

    // Shared temporary QSA tree KV + path-specific Indexer K slab (~1.6 MiB total across 10 layers!)
    GpuBuf       ws_qsa_tree_kv_;
    QsaTreeKvBuf qsa_tree_kv_[kQsaLayers];

    // DFlash2 workspace (sized for kMaxSlots concurrent draft!)
    GpuBuf ws_df2_slab_;
    DFlash2Workspace df2_ws_;

    // Shared double-buffered pinned host staging for async PLE prefetch (2*80 MiB) + 1 sync buffer (80 MiB)
    // Replaces max_slots*2*80 MiB (960 MiB on 6 slots) -> saves 720 MiB pinned OS RAM on Thor!
    struct PleBgEntry {
        int slot_id = -1;
        int off     = -1;
        int len     = 0;
        int buf_off = 0; // token offset inside h_ple_pf_pinned_[ple_bg_buf_]
    };
    bool has_bg_ple_for_slot(int slot_id) const {
        for (int i = 0; i < ple_bg_count_; ++i) {
            if (ple_bg_entries_[i].slot_id == slot_id) return true;
        }
        return false;
    }
    uint16_t*   h_ple_pf_pinned_[2] = {};            // 2 * [kMaxChunk, 2048] BF16 (160 MiB)
    uint16_t*   h_ple_sync_pinned_  = nullptr;       // 1 * [kMaxChunk, 2048] BF16 (80 MiB)
    std::thread ple_bg_th_;
    PleBgEntry  ple_bg_entries_[kMaxSlots];
    int         ple_bg_count_ = 0;
    int         ple_bg_buf_   = 0;
    uint16_t* h_ple_dec_pinned_ = nullptr;           // [kMaxSlots * 8, 2048] BF16 = 128 KiB (collision-free!)
    std::thread dec_ple_bg_th_;
    int         dec_ple_bg_B_ = 0;
    int         dec_ple_bg_sids_[kMaxSlots] = {};
    int32_t     dec_ple_bg_toks_[kMaxSlots] = {};
    int32_t*  h_ids_pinned_ = nullptr;               // [4096] I32
    float*    h_logits_one_ = nullptr;               // [248320] FP32 = 1 MiB
    float*    h_uni_pinned_ = nullptr;               // [kMaxSlots * 7] FP32
    const TokenClassTable* tok_class_tbl_ = nullptr; // optional read-only vocab class table for DRY / ThinkLoopGuard
};

} // namespace pico
