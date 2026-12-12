#include "dense.cuh"

#include <algorithm>
#include <cfloat>
#include <unordered_map>

namespace pico {

// ============================================================================
// Shared Blackwell sm_110a cuBLASLt Context + Cached Plan Tables (FP8 & NVFP4)
// ============================================================================
namespace {

struct LtPlan {
    cublasLtMatmulDesc_t   desc = nullptr;
    cublasLtMatrixLayout_t A    = nullptr;
    cublasLtMatrixLayout_t B    = nullptr;
    cublasLtMatrixLayout_t C    = nullptr;
    cublasLtMatrixLayout_t D    = nullptr;
    cublasLtMatmulAlgo_t   algo{};
};

struct LtGroupedPlan {
    cublasLtMatmulDesc_t   desc   = nullptr;
    cublasLtMatrixLayout_t A      = nullptr;
    cublasLtMatrixLayout_t B      = nullptr;
    cublasLtMatrixLayout_t D      = nullptr;
    cublasLtMatmulAlgo_t   algo{};
    const void*            last_As = nullptr;
    const void*            last_Bs = nullptr;
    const void*            last_m  = nullptr;
    const void*            last_n  = nullptr;
    const void*            last_k  = nullptr;
    const void*            last_lda = nullptr;
    const void*            last_ldb = nullptr;
    const void*            last_ldd = nullptr;
};

struct LtManager {
    static constexpr int    kNvfp4Slots     = 8;
    static constexpr size_t kNvfp4SlotWs    = 4ull << 20; // 8 * 4 MiB = 32 MiB exact!
    static constexpr int    kFastMpMax      = 256;        // mp = 16..4096 (step 16)
    LtContext ctx{};
    cublasLtMatmulDesc_t nvfp4_slot_desc[kNvfp4Slots] = {};
    LtPlan* nvfp4_gu_fast[kFastMpMax + 1]             = {};
    LtPlan* nvfp4_dn_fast[kFastMpMax + 1]             = {};
    std::unordered_map<uint64_t, LtPlan> bf16_plans;
    std::unordered_map<uint64_t, LtPlan> fp8_plans;
    std::unordered_map<uint64_t, LtPlan> fp8_fp8out_plans;
    std::unordered_map<uint64_t, LtPlan> nvfp4_plans;
    std::unordered_map<uint64_t, LtGroupedPlan> nvfp4_grouped_plans;
    std::unordered_map<uint64_t, cublasLtMatmulAlgo_t> nvfp4_grouped_algos;

    void ensure_init() {
        if (ctx.handle) return;
        CUBLAS_CHECK(cublasLtCreate(&ctx.handle));
        ctx.workspace_bytes = 32ull << 20;
        CUDA_CHECK(cudaMalloc(&ctx.workspace, ctx.workspace_bytes));
        CUDA_CHECK(cudaMalloc(&ctx.d_one, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ctx.d_part_amax, 128 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&ctx.d_x_scale, sizeof(float)));
        float one = 1.0f;
        CUDA_CHECK(cudaMemcpy(ctx.d_one, &one, sizeof(float), cudaMemcpyHostToDevice));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        const void* dummy_ptr = ctx.workspace;
        for (int s = 0; s < kNvfp4Slots; ++s) {
            CUBLAS_CHECK(cublasLtMatmulDescCreate(&nvfp4_slot_desc[s], CUBLAS_COMPUTE_32F, CUDA_R_32F));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(nvfp4_slot_desc[s], CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)));
        }
    }

    ~LtManager() {
        for (int s = 0; s < kNvfp4Slots; ++s) {
            if (nvfp4_slot_desc[s]) cublasLtMatmulDescDestroy(nvfp4_slot_desc[s]);
        }
        for (auto& kv : nvfp4_grouped_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.D)    cublasLtMatrixLayoutDestroy(kv.second.D);
        }
        for (auto& kv : nvfp4_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : bf16_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : fp8_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : fp8_fp8out_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
            if (kv.second.D)    cublasLtMatrixLayoutDestroy(kv.second.D);
        }
        if (ctx.d_x_scale)   cudaFree(ctx.d_x_scale);
        if (ctx.d_part_amax) cudaFree(ctx.d_part_amax);
        if (ctx.d_one)       cudaFree(ctx.d_one);
        if (ctx.workspace)   cudaFree(ctx.workspace);
        if (ctx.handle)      cublasLtDestroy(ctx.handle);
    }

    static inline uint64_t plan_key(int M_pad, int N, int K) {
        return ((uint64_t)(uint32_t)N << 40) | ((uint64_t)(uint32_t)M_pad << 20) | (uint64_t)(uint32_t)K;
    }

    LtPlan& get_bf16_plan(int M, int N, int K,
                          bool allow_autotune = true,
                          void* ext_tune_buf = nullptr,
                          size_t ext_tune_bytes = 0) {
        ensure_init();
        uint64_t key = plan_key(M, N, K);
        auto it = bf16_plans.find(key);
        if (it != bf16_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_16BF, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF, N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));
        cublasLtMatmulHeuristicResult_t res[16] = {};
        int ret = 0;
        const int req = (allow_autotune && M >= 256) ? 16 : 1;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, p.desc, p.A, p.B, p.C, p.C, pref, req, res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt BF16 heuristic failed for M=%d N=%d K=%d\n", M, N, K);
            std::exit(1);
        }
        p.algo = res[0].algo;

        static const bool bf16_autotune_en = []() {
            const char* e = std::getenv("PICO_FP8_AUTOTUNE");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (bf16_autotune_en && !allow_autotune && M >= 256) {
            // Wave-26D: Inherit pre-autotuned Thor algo from nearest cached M for same (N, K) -> ZERO live cudaMalloc/sync stall!
            int best_dist = INT_MAX;
            const cublasLtMatmulAlgo_t* best_cand = nullptr;
            for (const auto& kv : bf16_plans) {
                if ((int)(kv.first >> 40) == N && (int)(kv.first & 0xFFFFFULL) == K) {
                    const int m_other = (int)((kv.first >> 20) & 0xFFFFFULL);
                    const int d = std::abs(m_other - M);
                    if (d < best_dist) {
                        best_dist = d;
                        best_cand = &kv.second.algo;
                    }
                }
            }
            if (best_cand) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(ctx.handle, p.desc, p.A, p.B, p.C, p.C, best_cand, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ctx.workspace_bytes) {
                    p.algo = *best_cand;
                }
            }
        } else if (bf16_autotune_en && allow_autotune && M >= 256 && ret > 1) {
            auto al256 = [](size_t b) { return (b + 255ull) & ~255ull; };
            const size_t szA = al256((size_t)N * K * 2);
            const size_t szB = al256((size_t)M * K * 2);
            const size_t szD = al256((size_t)M * N * 2);
            const size_t need = szA + szB + szD;
            void* own_buf = nullptr;
            uint8_t* tbuf = nullptr;
            if (ext_tune_buf && ext_tune_bytes >= need) {
                tbuf = static_cast<uint8_t*>(ext_tune_buf);
            } else if (need <= kFp8ScratchBytes && cudaMalloc(&own_buf, need) == cudaSuccess) {
                CUDA_CHECK(cudaMemset(own_buf, 0x3c, need));
                tbuf = static_cast<uint8_t*>(own_buf);
            }
            if (tbuf) {
                const __nv_bfloat16* dA = reinterpret_cast<const __nv_bfloat16*>(tbuf);
                const __nv_bfloat16* dB = reinterpret_cast<const __nv_bfloat16*>(tbuf + szA);
                __nv_bfloat16*       dD = reinterpret_cast<__nv_bfloat16*>(tbuf + szA + szB);
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                CUDA_CHECK(cudaEventCreate(&e0));
                CUDA_CHECK(cudaEventCreate(&e1));
                const float alpha = 1.0f, beta = 0.0f;
                float best_ms = FLT_MAX;
                for (int i = 0; i < ret; ++i) {
                    if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    if (cublasLtMatmul(ctx.handle, p.desc, &alpha, dA, p.A, dB, p.B, &beta,
                                       dD, p.C, dD, p.C, &res[i].algo, ctx.workspace, ctx.workspace_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    CUDA_CHECK(cudaStreamSynchronize(0));
                    float ms[5];
                    for (int it = 0; it < 5; ++it) {
                        CUDA_CHECK(cudaEventRecord(e0, 0));
                        CUBLAS_CHECK(cublasLtMatmul(ctx.handle, p.desc, &alpha, dA, p.A, dB, p.B, &beta,
                                                    dD, p.C, dD, p.C, &res[i].algo, ctx.workspace, ctx.workspace_bytes, 0));
                        CUDA_CHECK(cudaEventRecord(e1, 0));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        CUDA_CHECK(cudaEventElapsedTime(&ms[it], e0, e1));
                    }
                    std::sort(ms, ms + 5);
                    if (ms[2] < best_ms) {
                        best_ms = ms[2];
                        p.algo = res[i].algo;
                    }
                }
                CUDA_CHECK(cudaEventDestroy(e0));
                CUDA_CHECK(cudaEventDestroy(e1));
                if (own_buf) cudaFree(own_buf);
            }
        }
        return bf16_plans.emplace(key, p).first->second;
    }

    LtPlan& get_fp8_plan(int M_pad, int N, int K,
                         bool allow_autotune = true,
                         void* ext_tune_buf = nullptr,
                         size_t ext_tune_bytes = 0) {
        ensure_init();
        uint64_t key = plan_key(M_pad, N, K);
        auto it = fp8_plans.find(key);
        if (it != fp8_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ctx.d_one, sizeof(ctx.d_one)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ctx.d_one, sizeof(ctx.d_one)));

        // Col-major: Y^T[N, M_pad] = W[K, N]^T @ X^T[K, M_pad]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_8F_E4M3, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));
        cublasLtMatmulHeuristicResult_t res[8] = {};
        int ret = 0;
        const int req = (allow_autotune && M_pad >= 1024) ? 8 : 1;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, p.desc, p.A, p.B, p.C, p.C, pref, req, res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt FP8 heuristic failed for M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res[0].algo;

        // One-time Thor sm_110a micro-autotune for large prefill FP8 shapes (M_pad >= 1024):
        // NVIDIA's default heur[0] targets 148-SM datacenter parts and can pick suboptimal tiles on 14-SM Thor
        // (e.g. cuBLAS 13.11 qkv_4k heur[0] vs heur[1] = -4.18ms, pleK_4k = -2.13ms, out_2k = -1.85ms!).
        static const bool fp8_autotune_en = []() {
            const char* e = std::getenv("PICO_FP8_AUTOTUNE");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (fp8_autotune_en && !allow_autotune && M_pad >= 1024) {
            // Wave-26D: Inherit pre-autotuned Thor algo from nearest cached M_pad for same (N, K) -> ZERO live cudaMalloc/sync stall!
            int best_dist = INT_MAX;
            const cublasLtMatmulAlgo_t* best_cand = nullptr;
            for (const auto& kv : fp8_plans) {
                if ((int)(kv.first >> 40) == N && (int)(kv.first & 0xFFFFFULL) == K) {
                    const int m_other = (int)((kv.first >> 20) & 0xFFFFFULL);
                    const int d = std::abs(m_other - M_pad);
                    if (d < best_dist) {
                        best_dist = d;
                        best_cand = &kv.second.algo;
                    }
                }
            }
            if (best_cand) {
                cublasLtMatmulHeuristicResult_t chk{};
                if (cublasLtMatmulAlgoCheck(ctx.handle, p.desc, p.A, p.B, p.C, p.C, best_cand, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= ctx.workspace_bytes) {
                    p.algo = *best_cand;
                }
            }
        } else if (fp8_autotune_en && allow_autotune && M_pad >= 1024 && ret > 1) {
            auto al256 = [](size_t b) { return (b + 255ull) & ~255ull; };
            const size_t szA = al256((size_t)N * K);
            const size_t szB = al256((size_t)M_pad * K);
            const size_t szD = al256((size_t)M_pad * N * 2);
            const size_t need = szA + szB + szD;
            void* own_buf = nullptr;
            uint8_t* tbuf = nullptr;
            if (ext_tune_buf && ext_tune_bytes >= need) {
                tbuf = static_cast<uint8_t*>(ext_tune_buf);
            } else if (need <= kFp8ScratchBytes && cudaMalloc(&own_buf, need) == cudaSuccess) {
                CUDA_CHECK(cudaMemset(own_buf, 0x38, need));
                tbuf = static_cast<uint8_t*>(own_buf);
            }
            if (tbuf) {
                const uint8_t* dA = tbuf;
                const uint8_t* dB = tbuf + szA;
                __nv_bfloat16* dD = reinterpret_cast<__nv_bfloat16*>(tbuf + szA + szB);
                cudaEvent_t e0 = nullptr, e1 = nullptr;
                CUDA_CHECK(cudaEventCreate(&e0));
                CUDA_CHECK(cudaEventCreate(&e1));
                const float alpha = 1.0f, beta = 0.0f;
                float best_ms = FLT_MAX;
                for (int i = 0; i < ret; ++i) {
                    if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    if (cublasLtMatmul(ctx.handle, p.desc, &alpha, dA, p.A, dB, p.B, &beta,
                                       dD, p.C, dD, p.C, &res[i].algo, ctx.workspace, ctx.workspace_bytes, 0) != CUBLAS_STATUS_SUCCESS) {
                        continue;
                    }
                    CUDA_CHECK(cudaStreamSynchronize(0));
                    float ms[3];
                    for (int it = 0; it < 3; ++it) {
                        CUDA_CHECK(cudaEventRecord(e0, 0));
                        CUBLAS_CHECK(cublasLtMatmul(ctx.handle, p.desc, &alpha, dA, p.A, dB, p.B, &beta,
                                                    dD, p.C, dD, p.C, &res[i].algo, ctx.workspace, ctx.workspace_bytes, 0));
                        CUDA_CHECK(cudaEventRecord(e1, 0));
                        CUDA_CHECK(cudaEventSynchronize(e1));
                        CUDA_CHECK(cudaEventElapsedTime(&ms[it], e0, e1));
                    }
                    std::sort(ms, ms + 3);
                    if (ms[1] < best_ms) {
                        best_ms = ms[1];
                        p.algo = res[i].algo;
                    }
                }
                CUDA_CHECK(cudaEventDestroy(e0));
                CUDA_CHECK(cudaEventDestroy(e1));
                if (own_buf) cudaFree(own_buf);
            }
        }
        return fp8_plans.emplace(key, p).first->second;
    }

    LtPlan& get_fp8_fp8out_plan(int M_pad, int N, int K) {
        ensure_init();
        uint64_t key = plan_key(M_pad, N, K);
        auto it = fp8_fp8out_plans.find(key);
        if (it != fp8_fp8out_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ctx.d_one, sizeof(ctx.d_one)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ctx.d_one, sizeof(ctx.d_one)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &ctx.d_one, sizeof(ctx.d_one)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_8F_E4M3, K, M_pad, K));
        // On Blackwell/Hopper cuBLASLt, C=BF16 with D=FP8_E4M3 (beta=0, C=nullptr) is the standard FP8-out path!
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.D, CUDA_R_8F_E4M3, N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));
        cublasLtMatmulHeuristicResult_t res{};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, p.desc, p.A, p.B, p.C, p.D, pref, 1, &res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt FP8->FP8 heuristic failed for M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res.algo;
        return fp8_fp8out_plans.emplace(key, p).first->second;
    }

    LtPlan& get_nvfp4_plan(int M_pad, int N, int K) {
        ensure_init();
        const int idx = M_pad >> 4;
        if ((M_pad & 15) == 0 && idx >= 1 && idx <= kFastMpMax) {
            if (N == 2 * kMoeFF && K == kHidden && nvfp4_gu_fast[idx]) return *nvfp4_gu_fast[idx];
            if (N == kHidden    && K == kMoeFF  && nvfp4_dn_fast[idx]) return *nvfp4_dn_fast[idx];
        }
        uint64_t key = plan_key(M_pad, N, K);
        auto it = nvfp4_plans.find(key);
        if (it != nvfp4_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_4F_E2M1, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_4F_E2M1, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        const size_t max_ws = kNvfp4SlotWs;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
        cublasLtMatmulHeuristicResult_t res{};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, nvfp4_slot_desc[0], p.A, p.B, p.C, p.C, pref, 1, &res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt NVFP4 heuristic failed for M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res.algo;
        LtPlan& stored = nvfp4_plans.emplace(key, p).first->second;
        if ((M_pad & 15) == 0 && idx >= 1 && idx <= kFastMpMax) {
            if (N == 2 * kMoeFF && K == kHidden) nvfp4_gu_fast[idx] = &stored;
            if (N == kHidden    && K == kMoeFF)  nvfp4_dn_fast[idx] = &stored;
        }
        return stored;
    }

    LtGroupedPlan& get_nvfp4_grouped_plan(int slot, int G, int N, int K, int avg_m,
                                          const void* d_As_ptrs, const void* d_Bs_ptrs,
                                          const int32_t* d_m_arr, const int32_t* d_n_arr, const int32_t* d_k_arr,
                                          const int32_t* d_lda_arr, const int32_t* d_ldb_arr, const int32_t* d_ldd_arr) {
        ensure_init();
        const int avg_b = (avg_m <= 32) ? 32 : ((avg_m <= 64) ? 64 : ((avg_m <= 128) ? 128 : ((avg_m <= 256) ? 256 : ((avg_m <= 512) ? 512 : 768))));
        const uint64_t key = ((uint64_t)(uint32_t)(slot & 127) << 56)
                           | ((uint64_t)(uint32_t)(G & 0x3FF) << 44)
                           | ((uint64_t)(uint32_t)(avg_b & 0x3FF) << 32)
                           | ((uint64_t)(uint32_t)(N & 0xFFFF) << 16)
                           | (uint64_t)(uint32_t)(K & 0xFFFF);
        auto it = nvfp4_grouped_plans.find(key);
        if (it != nvfp4_grouped_plans.end()) {
            LtGroupedPlan& gp = it->second;
            if (gp.last_As != d_As_ptrs) {
                CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_As_ptrs, sizeof(d_As_ptrs)));
                gp.last_As = d_As_ptrs;
            }
            if (gp.last_Bs != d_Bs_ptrs) {
                CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_Bs_ptrs, sizeof(d_Bs_ptrs)));
                gp.last_Bs = d_Bs_ptrs;
            }
            if (gp.last_m != d_m_arr || gp.last_n != d_n_arr || gp.last_k != d_k_arr ||
                gp.last_lda != d_lda_arr || gp.last_ldb != d_ldb_arr || gp.last_ldd != d_ldd_arr) {
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.A, CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, &d_k_arr,   sizeof(d_k_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.A, CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY, &d_m_arr,   sizeof(d_m_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.A, CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,   &d_lda_arr, sizeof(d_lda_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.B, CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, &d_k_arr,   sizeof(d_k_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.B, CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY, &d_n_arr,   sizeof(d_n_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.B, CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,   &d_ldb_arr, sizeof(d_ldb_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.D, CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY, &d_m_arr,   sizeof(d_m_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.D, CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY, &d_n_arr,   sizeof(d_n_arr)));
                CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(gp.D, CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,   &d_ldd_arr, sizeof(d_ldd_arr)));
                gp.last_m = d_m_arr; gp.last_n = d_n_arr; gp.last_k = d_k_arr;
                gp.last_lda = d_lda_arr; gp.last_ldb = d_ldb_arr; gp.last_ldd = d_ldd_arr;
            }
            return gp;
        }

        LtGroupedPlan gp{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&gp.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_As_ptrs, sizeof(d_As_ptrs)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(gp.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_Bs_ptrs, sizeof(d_Bs_ptrs)));
        gp.last_As = d_As_ptrs; gp.last_Bs = d_Bs_ptrs;

        CUBLAS_CHECK(cublasLtGroupedMatrixLayoutCreate(&gp.A, CUDA_R_4F_E2M1, G, d_k_arr, d_m_arr, d_lda_arr));
        CUBLAS_CHECK(cublasLtGroupedMatrixLayoutCreate(&gp.B, CUDA_R_4F_E2M1, G, d_k_arr, d_n_arr, d_ldb_arr));
        CUBLAS_CHECK(cublasLtGroupedMatrixLayoutCreate(&gp.D, CUDA_R_16BF,    G, d_m_arr, d_n_arr, d_ldd_arr));
        gp.last_m = d_m_arr; gp.last_n = d_n_arr; gp.last_k = d_k_arr;
        gp.last_lda = d_lda_arr; gp.last_ldb = d_ldb_arr; gp.last_ldd = d_ldd_arr;

        const uint64_t algo_key = key & 0x00FFFFFFFFFFFFFFULL; // Independent of slot -> 1x heuristic query instead of 32x!
        auto ait = nvfp4_grouped_algos.find(algo_key);
        if (ait != nvfp4_grouped_algos.end()) {
            gp.algo = ait->second;
            return nvfp4_grouped_plans.emplace(key, gp).first->second;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        // Attrs 13/14/15 introduced in cuBLAS 13.4+; binary expects 8-byte int64_t (verified on sm_110a)!
        const int64_t avgK = (int64_t)K;
        const int64_t avgM = (int64_t)N;
        const int64_t avgN = (int64_t)avg_b;
        constexpr cublasLtMatmulPreferenceAttributes_t kPrefAvgK = static_cast<cublasLtMatmulPreferenceAttributes_t>(13);
        constexpr cublasLtMatmulPreferenceAttributes_t kPrefAvgM = static_cast<cublasLtMatmulPreferenceAttributes_t>(14);
        constexpr cublasLtMatmulPreferenceAttributes_t kPrefAvgN = static_cast<cublasLtMatmulPreferenceAttributes_t>(15);
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, kPrefAvgK, &avgK, sizeof(avgK)));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, kPrefAvgM, &avgM, sizeof(avgM)));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, kPrefAvgN, &avgN, sizeof(avgN)));
        const size_t max_ws = kNvfp4SlotWs;
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));

        cublasLtMatmulHeuristicResult_t res[16] = {};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, gp.desc, gp.A, gp.B, gp.D, gp.D, pref, 16, res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt Grouped NVFP4 heuristic failed for G=%d avgM=%d N=%d K=%d\n",
                    G, avg_b, N, K);
            std::exit(1);
        }
        static const int grp_heur_idx = []() {
            const char* e = std::getenv("PICO_MOE_GRP_HEUR");
            return e ? std::atoi(e) : 0;
        }();
        static const int grp_heur_gu = []() {
            const char* e = std::getenv("PICO_MOE_GRP_HEUR_GU");
            return e ? std::atoi(e) : -1;
        }();
        static const int grp_heur_dn = []() {
            const char* e = std::getenv("PICO_MOE_GRP_HEUR_DN");
            return e ? std::atoi(e) : -1;
        }();
        const int want = (K == kHidden && grp_heur_gu >= 0) ? grp_heur_gu
                       : ((K == kMoeFF && grp_heur_dn >= 0) ? grp_heur_dn : grp_heur_idx);
        const int pick = std::max(0, std::min(ret - 1, want));
        if (std::getenv("PICO_SUBPROF") && slot == 0) {
            fprintf(stderr, "[subprof LT_GRP] G=%d avg=%d N=%d K=%d ret=%d pick=%d\n", G, avg_b, N, K, ret, pick);
        }
        gp.algo = res[pick].algo;
        nvfp4_grouped_algos.emplace(algo_key, gp.algo);
        return nvfp4_grouped_plans.emplace(key, gp).first->second;
    }
};

LtManager& lt_mgr() {
    static LtManager mgr;
    return mgr;
}

// Fast 2-pass per-tensor BF16 -> FP8-E4M3 dynamic activation quantizer (0 atomics, 0 cudaMemset!)
constexpr int kAmaxBlocks = 112;

__global__ void k_amax_bf16_u4(const __nv_bfloat16* __restrict__ X,
                               float* __restrict__ part_amax,
                               size_t total_u4) {
    const uint4* xu = reinterpret_cast<const uint4*>(X);
    float mx = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_u4;
         idx += (size_t)gridDim.x * blockDim.x) {
        uint4 v = __ldg(xu + idx);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    }
    mx = warp_reduce_max(mx);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) part_amax[blockIdx.x] = v;
    }
}

// Wave-5F: 256-bit v8 BF16 amax, BF16->FP8 quant (32B read + 16B uint4 store!), and col-scale!
__global__ void k_amax_bf16_v8(const __nv_bfloat16* __restrict__ X,
                               float* __restrict__ part_amax,
                               size_t total_v8) {
    float mx = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_v8;
         idx += (size_t)gridDim.x * blockDim.x) {
        uint32_t v[8];
        ld_v8_u32(X + idx * 16, v);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(v);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 f = __bfloat1622float2(p[j]);
            mx = fmaxf(mx, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    mx = warp_reduce_max(mx);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) part_amax[blockIdx.x] = v;
    }
}

__global__ void k_bf16_to_fp8_v8(const __nv_bfloat16* __restrict__ X,
                                 uint8_t* __restrict__ X_fp8,
                                 const float* __restrict__ part_amax,
                                 float* __restrict__ d_x_scale,
                                 int M, int M_pad, int K) {
    __shared__ float sm_inv;
    if (threadIdx.x < 32) {
        float mx = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int bi = threadIdx.x + j * 32;
            if (bi < kAmaxBlocks) mx = fmaxf(mx, __ldg(part_amax + bi));
        }
        mx = warp_reduce_max(mx);
        if (threadIdx.x == 0) {
            float sc = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
            if (blockIdx.x == 0) *d_x_scale = sc;
            sm_inv = 1.0f / sc;
        }
    }
    __syncthreads();

    const float inv_sc = sm_inv;
    const int k_v8 = K >> 4; // 16 BF16 (32B) -> 16 FP8 (16B uint4!)
    const size_t total_v8 = (size_t)M_pad * k_v8;
    const size_t valid_v8 = (size_t)M * k_v8;
    uint4* du = reinterpret_cast<uint4*>(X_fp8);

    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_v8;
         idx += (size_t)gridDim.x * blockDim.x) {
        if (idx < valid_v8) {
            uint32_t v[8];
            ld_v8_u32(X + idx * 16, v);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(v);
            uint32_t w[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f0 = __bfloat1622float2(p[q * 2 + 0]);
                const float2 f1 = __bfloat1622float2(p[q * 2 + 1]);
                const uint16_t q0 = f32x2_to_fp8x2_u16(f0.x * inv_sc, f0.y * inv_sc);
                const uint16_t q1 = f32x2_to_fp8x2_u16(f1.x * inv_sc, f1.y * inv_sc);
                w[q] = (uint32_t)q0 | ((uint32_t)q1 << 16);
            }
            du[idx] = make_uint4(w[0], w[1], w[2], w[3]);
        } else {
            du[idx] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <bool ACCUM>
__global__ void k_apply_col_scale_bf16_v8(const __nv_bfloat16* __restrict__ src,
                                          const float* __restrict__ col_scale,
                                          __nv_bfloat16* __restrict__ dst,
                                          int M, int N) {
    const int row  = (int)blockIdx.x;
    if (row >= M) return;
    const int n_v8 = N >> 4;
    const __nv_bfloat16* sr = src + (size_t)row * N;
    __nv_bfloat16*       dr = dst + (size_t)row * N;
    for (int c = (int)threadIdx.x; c < n_v8; c += (int)blockDim.x) {
        uint32_t v[8];
        ld_v8_u32(sr + (size_t)c * 16, v);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(v);
        const float4* sp = reinterpret_cast<const float4*>(col_scale) + c * 4;
        uint32_t ov[8];
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(ov);
        if constexpr (ACCUM) {
            uint32_t old[8];
            ld_v8_u32(dr + (size_t)c * 16, old);
            const __nv_bfloat162* oldp = reinterpret_cast<const __nv_bfloat162*>(old);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 sc = __ldg(sp + q);
                const float2 f0 = __bfloat1622float2(p[q * 2 + 0]);
                const float2 f1 = __bfloat1622float2(p[q * 2 + 1]);
                const float2 o0 = __bfloat1622float2(oldp[q * 2 + 0]);
                const float2 o1 = __bfloat1622float2(oldp[q * 2 + 1]);
                op[q * 2 + 0] = __floats2bfloat162_rn(fmaf(f0.x, sc.x, o0.x), fmaf(f0.y, sc.y, o0.y));
                op[q * 2 + 1] = __floats2bfloat162_rn(fmaf(f1.x, sc.z, o1.x), fmaf(f1.y, sc.w, o1.y));
            }
        } else {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 sc = __ldg(sp + q);
                const float2 f0 = __bfloat1622float2(p[q * 2 + 0]);
                const float2 f1 = __bfloat1622float2(p[q * 2 + 1]);
                op[q * 2 + 0] = __floats2bfloat162_rn(f0.x * sc.x, f0.y * sc.y);
                op[q * 2 + 1] = __floats2bfloat162_rn(f1.x * sc.z, f1.y * sc.w);
            }
        }
        st_v8_u32(dr + (size_t)c * 16, ov);
    }
}

__global__ void k_bf16_to_fp8_u4(const __nv_bfloat16* __restrict__ X,
                                 uint8_t* __restrict__ X_fp8,
                                 const float* __restrict__ part_amax,
                                 float* __restrict__ d_x_scale,
                                 int M, int M_pad, int K) {
    __shared__ float sm_inv;
    if (threadIdx.x < 32) {
        float mx = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int bi = threadIdx.x + j * 32;
            if (bi < kAmaxBlocks) mx = fmaxf(mx, __ldg(part_amax + bi));
        }
        mx = warp_reduce_max(mx);
        if (threadIdx.x == 0) {
            float sc = (mx > 1e-12f) ? (mx / 448.0f) : 1.0f;
            if (blockIdx.x == 0) *d_x_scale = sc;
            sm_inv = 1.0f / sc;
        }
    }
    __syncthreads();

    const float inv_sc = sm_inv;
    const int k_u4 = K >> 3; // 8 BF16 per uint4 -> 8 FP8 per uint2
    const size_t total_u4 = (size_t)M_pad * k_u4;
    const size_t valid_u4 = (size_t)M * k_u4;
    const uint4* xu = reinterpret_cast<const uint4*>(X);
    uint2* du = reinterpret_cast<uint2*>(X_fp8);

    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total_u4;
         idx += (size_t)gridDim.x * blockDim.x) {
        if (idx < valid_u4) {
            uint4 v = __ldg(xu + idx);
            const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
            float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
            float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
            uint16_t q0 = f32x2_to_fp8x2_u16(f0.x * inv_sc, f0.y * inv_sc);
            uint16_t q1 = f32x2_to_fp8x2_u16(f1.x * inv_sc, f1.y * inv_sc);
            uint16_t q2 = f32x2_to_fp8x2_u16(f2.x * inv_sc, f2.y * inv_sc);
            uint16_t q3 = f32x2_to_fp8x2_u16(f3.x * inv_sc, f3.y * inv_sc);
            du[idx] = make_uint2((uint32_t)q0 | ((uint32_t)q1 << 16),
                                 (uint32_t)q2 | ((uint32_t)q3 << 16));
        } else {
            du[idx] = make_uint2(0u, 0u);
        }
    }
}

template <bool ACCUM>
__global__ void k_apply_col_scale_bf16(const __nv_bfloat16* __restrict__ src,
                                       const float* __restrict__ col_scale,
                                       __nv_bfloat16* __restrict__ dst,
                                       int M, int N) {
    const int n_u4 = N >> 3;
    const size_t total = (size_t)M * n_u4;
    const uint4* su = reinterpret_cast<const uint4*>(src);
    uint4* du = reinterpret_cast<uint4*>(dst);
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < total;
         idx += (size_t)gridDim.x * blockDim.x) {
        const int col_u4 = (int)(idx % n_u4);
        const float4 s0 = __ldg(reinterpret_cast<const float4*>(col_scale) + col_u4 * 2 + 0);
        const float4 s1 = __ldg(reinterpret_cast<const float4*>(col_scale) + col_u4 * 2 + 1);
        uint4 v = __ldg(su + idx);
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
        float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
        float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
        f0.x *= s0.x; f0.y *= s0.y; f1.x *= s0.z; f1.y *= s0.w;
        f2.x *= s1.x; f2.y *= s1.y; f3.x *= s1.z; f3.y *= s1.w;
        if constexpr (ACCUM) {
            uint4 old = du[idx];
            const __nv_bfloat162* op = reinterpret_cast<const __nv_bfloat162*>(&old);
            float2 o0 = __bfloat1622float2(op[0]), o1 = __bfloat1622float2(op[1]);
            float2 o2 = __bfloat1622float2(op[2]), o3 = __bfloat1622float2(op[3]);
            f0.x += o0.x; f0.y += o0.y; f1.x += o1.x; f1.y += o1.y;
            f2.x += o2.x; f2.y += o2.y; f3.x += o3.x; f3.y += o3.y;
        }
        uint4 out;
        __nv_bfloat162* op2 = reinterpret_cast<__nv_bfloat162*>(&out);
        op2[0] = __float22bfloat162_rn(f0);
        op2[1] = __float22bfloat162_rn(f1);
        op2[2] = __float22bfloat162_rn(f2);
        op2[3] = __float22bfloat162_rn(f3);
        du[idx] = out;
    }
}

// ============================================================================
// Warp-Specialized Small-M (M = 1..8) BF16 GEMV/GEMM tuned for Thor sm_110a
// 8 warps/block = 8 output rows/block; each warp streams weight row ONCE in
// 128-bit (uint4 = 8 BF16) chunks across all M tokens simultaneously!
// ============================================================================
template <int M_VAL, bool ACCUM, bool OUT_F32>
__global__ void k_bf16_smallm(const __nv_bfloat16* __restrict__ W,
                              const __nv_bfloat16* __restrict__ X,
                              void* __restrict__ Y_void,
                              int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_vecs = K >> 3; // 8 BF16 per uint4

    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 wv = __ldg(w_vec + kv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);

#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)m * K);
            uint4 xv = __ldg(x_vec + kv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
            acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
            acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
            acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
            acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
            acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
            acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
            acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
        }
    }

#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + row] += s;
                else                 Yf[(size_t)m * N + row] = s;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) {
                    s += bf16_to_f32(Yb[(size_t)m * N + row]);
                }
                Yb[(size_t)m * N + row] = f32_to_bf16(s);
            }
        }
    }
}

// Generic M <= 8 fallback (e.g. M=3,5,6,7)
template <bool ACCUM, bool OUT_F32>
__global__ void k_bf16_smallm_dyn(const __nv_bfloat16* __restrict__ W,
                                  const __nv_bfloat16* __restrict__ X,
                                  void* __restrict__ Y_void,
                                  int M, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_vecs = K >> 3;

    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int kv = lane; kv < k_vecs; kv += 32) {
        uint4 wv = __ldg(w_vec + kv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf0 = __bfloat1622float2(wp[0]);
        float2 wf1 = __bfloat1622float2(wp[1]);
        float2 wf2 = __bfloat1622float2(wp[2]);
        float2 wf3 = __bfloat1622float2(wp[3]);
        for (int m = 0; m < M; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)m * K);
            uint4 xv = __ldg(x_vec + kv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            float2 xf0 = __bfloat1622float2(xp[0]);
            float2 xf1 = __bfloat1622float2(xp[1]);
            float2 xf2 = __bfloat1622float2(xp[2]);
            float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(wf0.x, xf0.x, acc[m]);
            acc[m] = fmaf(wf0.y, xf0.y, acc[m]);
            acc[m] = fmaf(wf1.x, xf1.x, acc[m]);
            acc[m] = fmaf(wf1.y, xf1.y, acc[m]);
            acc[m] = fmaf(wf2.x, xf2.x, acc[m]);
            acc[m] = fmaf(wf2.y, xf2.y, acc[m]);
            acc[m] = fmaf(wf3.x, xf3.x, acc[m]);
            acc[m] = fmaf(wf3.y, xf3.y, acc[m]);
        }
    }

    for (int m = 0; m < M; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + row] += s;
                else                 Yf[(size_t)m * N + row] = s;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) s += bf16_to_f32(Yb[(size_t)m * N + row]);
                Yb[(size_t)m * N + row] = f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// Warp-Specialized Small-M (M = 1..8) FP8-E4M3 Rowwise GEMV/GEMM (2x BW!)
// Each uint4 loads 16 FP8-E4M3 weights -> converted via sm_110a cvt.rn.f16x2.e4m3x2
// ============================================================================
__device__ __forceinline__ void fp8x4_to_f32x4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short lo = (unsigned short)(w & 0xFFFFu);
    unsigned short hi = (unsigned short)(w >> 16);
    unsigned int h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    f0 = p0.x; f1 = p0.y; f2 = p1.x; f3 = p1.y;
#else
    f0 = fp8_e4m3_to_f32((uint8_t)(w & 0xFFu));
    f1 = fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu));
    f2 = fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu));
    f3 = fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu));
#endif
}

template <int M_VAL, bool ACCUM, bool OUT_F32>
__global__ void k_fp8_smallm(const uint8_t* __restrict__ W,
                             const float* __restrict__ row_scale,
                             const __nv_bfloat16* __restrict__ X,
                             void* __restrict__ Y_void,
                             int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_chunks = K >> 4; // 16 FP8 per uint4

    float acc[M_VAL];
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) acc[m] = 0.0f;

    for (int kc = lane; kc < k_chunks; kc += 32) {
        uint4 wv = __ldg(w_vec + kc);
        float w0[4], w1[4], w2[4], w3[4];
        fp8x4_to_f32x4(wv.x, w0[0], w0[1], w0[2], w0[3]);
        fp8x4_to_f32x4(wv.y, w1[0], w1[1], w1[2], w1[3]);
        fp8x4_to_f32x4(wv.z, w2[0], w2[1], w2[2], w2[3]);
        fp8x4_to_f32x4(wv.w, w3[0], w3[1], w3[2], w3[3]);

#pragma unroll
        for (int m = 0; m < M_VAL; ++m) {
            const uint4* xv_base = reinterpret_cast<const uint4*>(X + (size_t)m * K + (size_t)kc * 16);
            uint4 xa = __ldg(xv_base + 0);
            uint4 xb = __ldg(xv_base + 1);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float2 f0 = __bfloat1622float2(pa[0]), f1 = __bfloat1622float2(pa[1]);
            float2 f2 = __bfloat1622float2(pa[2]), f3 = __bfloat1622float2(pa[3]);
            float2 f4 = __bfloat1622float2(pb[0]), f5 = __bfloat1622float2(pb[1]);
            float2 f6 = __bfloat1622float2(pb[2]), f7 = __bfloat1622float2(pb[3]);
            acc[m] = fmaf(w0[0], f0.x, acc[m]); acc[m] = fmaf(w0[1], f0.y, acc[m]);
            acc[m] = fmaf(w0[2], f1.x, acc[m]); acc[m] = fmaf(w0[3], f1.y, acc[m]);
            acc[m] = fmaf(w1[0], f2.x, acc[m]); acc[m] = fmaf(w1[1], f2.y, acc[m]);
            acc[m] = fmaf(w1[2], f3.x, acc[m]); acc[m] = fmaf(w1[3], f3.y, acc[m]);
            acc[m] = fmaf(w2[0], f4.x, acc[m]); acc[m] = fmaf(w2[1], f4.y, acc[m]);
            acc[m] = fmaf(w2[2], f5.x, acc[m]); acc[m] = fmaf(w2[3], f5.y, acc[m]);
            acc[m] = fmaf(w3[0], f6.x, acc[m]); acc[m] = fmaf(w3[1], f6.y, acc[m]);
            acc[m] = fmaf(w3[2], f7.x, acc[m]); acc[m] = fmaf(w3[3], f7.y, acc[m]);
        }
    }

    const float sc = __ldg(row_scale + row);
#pragma unroll
    for (int m = 0; m < M_VAL; ++m) {
        float s = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + row] += s;
                else                 Yf[(size_t)m * N + row] = s;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) s += bf16_to_f32(Yb[(size_t)m * N + row]);
                Yb[(size_t)m * N + row] = f32_to_bf16(s);
            }
        }
    }
}

template <bool ACCUM, bool OUT_F32>
__global__ void k_fp8_smallm_dyn(const uint8_t* __restrict__ W,
                                 const float* __restrict__ row_scale,
                                 const __nv_bfloat16* __restrict__ X,
                                 void* __restrict__ Y_void,
                                 int M, int N, int K) {
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_chunks = K >> 4;

    float acc[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) acc[m] = 0.0f;

    for (int kc = lane; kc < k_chunks; kc += 32) {
        uint4 wv = __ldg(w_vec + kc);
        float w0[4], w1[4], w2[4], w3[4];
        fp8x4_to_f32x4(wv.x, w0[0], w0[1], w0[2], w0[3]);
        fp8x4_to_f32x4(wv.y, w1[0], w1[1], w1[2], w1[3]);
        fp8x4_to_f32x4(wv.z, w2[0], w2[1], w2[2], w2[3]);
        fp8x4_to_f32x4(wv.w, w3[0], w3[1], w3[2], w3[3]);
        for (int m = 0; m < M; ++m) {
            const uint4* xv_base = reinterpret_cast<const uint4*>(X + (size_t)m * K + (size_t)kc * 16);
            uint4 xa = __ldg(xv_base + 0);
            uint4 xb = __ldg(xv_base + 1);
            const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
            const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
            float2 f0 = __bfloat1622float2(pa[0]), f1 = __bfloat1622float2(pa[1]);
            float2 f2 = __bfloat1622float2(pa[2]), f3 = __bfloat1622float2(pa[3]);
            float2 f4 = __bfloat1622float2(pb[0]), f5 = __bfloat1622float2(pb[1]);
            float2 f6 = __bfloat1622float2(pb[2]), f7 = __bfloat1622float2(pb[3]);
            acc[m] = fmaf(w0[0], f0.x, acc[m]); acc[m] = fmaf(w0[1], f0.y, acc[m]);
            acc[m] = fmaf(w0[2], f1.x, acc[m]); acc[m] = fmaf(w0[3], f1.y, acc[m]);
            acc[m] = fmaf(w1[0], f2.x, acc[m]); acc[m] = fmaf(w1[1], f2.y, acc[m]);
            acc[m] = fmaf(w1[2], f3.x, acc[m]); acc[m] = fmaf(w1[3], f3.y, acc[m]);
            acc[m] = fmaf(w2[0], f4.x, acc[m]); acc[m] = fmaf(w2[1], f4.y, acc[m]);
            acc[m] = fmaf(w2[2], f5.x, acc[m]); acc[m] = fmaf(w2[3], f5.y, acc[m]);
            acc[m] = fmaf(w3[0], f6.x, acc[m]); acc[m] = fmaf(w3[1], f6.y, acc[m]);
            acc[m] = fmaf(w3[2], f7.x, acc[m]); acc[m] = fmaf(w3[3], f7.y, acc[m]);
        }
    }

    const float sc = __ldg(row_scale + row);
    for (int m = 0; m < M; ++m) {
        float s = warp_reduce_sum(acc[m]) * sc;
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + row] += s;
                else                 Yf[(size_t)m * N + row] = s;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) s += bf16_to_f32(Yb[(size_t)m * N + row]);
                Yb[(size_t)m * N + row] = f32_to_bf16(s);
            }
        }
    }
}

__global__ void k_dequant_fp8_to_bf16_v8(const uint8_t* __restrict__ src,
                                         const float* __restrict__ row_scale,
                                         __nv_bfloat16* __restrict__ dst,
                                         int N, int K) {
    const int row  = (int)blockIdx.x;
    if (row >= N) return;
    const int k_u4 = K >> 4; // 16 FP8 -> 16 BF16 (32B st_v8!)
    const uint4* sr = reinterpret_cast<const uint4*>(src + (size_t)row * K);
    __nv_bfloat16* dr = dst + (size_t)row * K;
    const float sc = __ldg(row_scale + row);
    auto conv4 = [&](uint32_t u, uint32_t& o0, uint32_t& o1) {
        float f0, f1, f2, f3;
        fp8x4_to_f32x4(u, f0, f1, f2, f3);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0 * sc, f1 * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f2 * sc, f3 * sc);
        o0 = *reinterpret_cast<uint32_t*>(&b0);
        o1 = *reinterpret_cast<uint32_t*>(&b1);
    };
    for (int ku = (int)threadIdx.x; ku < k_u4; ku += (int)blockDim.x) {
        const uint4 w = __ldg(sr + ku);
        uint32_t ov[8];
        conv4(w.x, ov[0], ov[1]);
        conv4(w.y, ov[2], ov[3]);
        conv4(w.z, ov[4], ov[5]);
        conv4(w.w, ov[6], ov[7]);
        st_v8_u32(dr + (size_t)ku * 16, ov);
    }
}

__global__ void k_dequant_fp8_to_bf16(const uint8_t* __restrict__ src,
                                      const float* __restrict__ row_scale,
                                      __nv_bfloat16* __restrict__ dst,
                                      int N, int K) {
    const int k_u4 = K >> 4; // 16 FP8 per uint4
    const size_t total = (size_t)N * k_u4;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / k_u4);
    const int ku  = (int)(idx % k_u4);
    const uint4 w = __ldg(reinterpret_cast<const uint4*>(src + (size_t)row * K) + ku);
    const float sc = __ldg(row_scale + row);
    auto conv4 = [&](uint32_t u, uint32_t& o0, uint32_t& o1) {
        float f0, f1, f2, f3;
        fp8x4_to_f32x4(u, f0, f1, f2, f3);
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0 * sc, f1 * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f2 * sc, f3 * sc);
        o0 = *reinterpret_cast<uint32_t*>(&b0);
        o1 = *reinterpret_cast<uint32_t*>(&b1);
    };
    uint4 out0, out1;
    conv4(w.x, out0.x, out0.y);
    conv4(w.y, out0.z, out0.w);
    conv4(w.z, out1.x, out1.y);
    conv4(w.w, out1.z, out1.w);
    uint4* d4 = reinterpret_cast<uint4*>(dst + (size_t)row * K) + ku * 2;
    d4[0] = out0;
    d4[1] = out1;
}

// ============================================================================
// Tensor Core mma.sync.aligned.m16n8k16 Small-M (M = 2..32) BF16 & FP8 GEMM!
// 4 warps/block (128 threads) = 64 output rows/block (16 rows/warp).
// Reads weights ONCE per M_TILES*8 tokens -> 4x weight amortization for 4-slot batch!
// Zero SMEM, zero warp shuffles, 100% BF16 overflow-proof, 100% CUDA Graph safe!
// ============================================================================
template <int M_TILES, bool ACCUM, bool OUT_F32>
__global__ void k_bf16_mma_smallm(const __nv_bfloat16* __restrict__ W,
                                  const __nv_bfloat16* __restrict__ X,
                                  void* __restrict__ Y_void,
                                  int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;          // 0..7
    const int tid  = lane & 3;           // 0..3
    const int warp_row = (blockIdx.x * (blockDim.x >> 5) + wid) * 16;
    const int row0 = warp_row + gid;
    const int row1 = warp_row + 8 + gid;

    const int k_u4 = K >> 3;             // 8 BF16 per uint4
    const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
    const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    for (int ku = 0; ku < k_u4; ku += 4) {
        uint4 w0 = W0_u4 ? __ldg(W0_u4 + ku + tid) : z4;
        uint4 w1 = W1_u4 ? __ldg(W1_u4 + ku + tid) : z4;
        uint32_t a0[4] = {w0.x, w1.x, w0.y, w1.y};
        uint32_t a1[4] = {w0.z, w1.z, w0.w, w1.w};

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            uint4 xv = (mr < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)mr * K) + ku + tid) : z4;
            mma_bf16_m16n8k16(d[mt], a0, xv.x, xv.y);
            mma_bf16_m16n8k16(d[mt], a1, xv.z, xv.w);
        }
    }

    auto store_val = [&](int r, int m, float val) {
        if (r >= N || m >= M) return;
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[(size_t)m * N + r] += val;
            else                 Yf[(size_t)m * N + r] = val;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) val += bf16_to_f32(Yb[(size_t)m * N + r]);
            Yb[(size_t)m * N + r] = f32_to_bf16(val);
        }
    };
    const int m0 = tid * 2;
    const int m1 = m0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        store_val(row0, mt * 8 + m0, d[mt][0]);
        store_val(row0, mt * 8 + m1, d[mt][1]);
        store_val(row1, mt * 8 + m0, d[mt][2]);
        store_val(row1, mt * 8 + m1, d[mt][3]);
    }
}

// Split-K-8 Tensor Core MMA for small-N (N <= 512, K >= 1024): 8 warps collaborate along K!
// Eliminates SM under-utilization on 14 SMs (e.g. hc.down [256,8192]: 16->128 active warps!).
template <int M_TILES, bool ACCUM, bool OUT_F32>
__global__ void k_bf16_mma_splitk8(const __nv_bfloat16* __restrict__ W,
                                   const __nv_bfloat16* __restrict__ X,
                                   void* __restrict__ Y_void,
                                   int M, int N, int K) {
    const int wid  = threadIdx.x >> 5; // 0..7 -> K split
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const int n_k32 = K >> 5;
    const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
    const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0, 0, 0, 0);

    for (int k32 = wid; k32 < n_k32; k32 += 8) {
        const int ku = k32 * 4 + tid;
        uint4 w0 = W0_u4 ? __ldg(W0_u4 + ku) : z4;
        uint4 w1 = W1_u4 ? __ldg(W1_u4 + ku) : z4;
        uint32_t a0[4] = {w0.x, w1.x, w0.y, w1.y};
        uint32_t a1[4] = {w0.z, w1.z, w0.w, w1.w};
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            uint4 xv = (mr < M) ? __ldg(reinterpret_cast<const uint4*>(X + (size_t)mr * K) + ku) : z4;
            mma_bf16_m16n8k16(d[mt], a0, xv.x, xv.y);
            mma_bf16_m16n8k16(d[mt], a1, xv.z, xv.w);
        }
    }

    __shared__ float sm_red[8][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm_red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        auto store_val = [&](int r, int m, float val) {
            if (r >= N || m >= M) return;
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + r] += val;
                else                 Yf[(size_t)m * N + r] = val;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) val += bf16_to_f32(Yb[(size_t)m * N + r]);
                Yb[(size_t)m * N + r] = f32_to_bf16(val);
            }
        };
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm_red[w][lane][mt * 4 + r];
            }
            store_val(row0, mt * 8 + m0, s[0]); store_val(row0, mt * 8 + m1, s[1]);
            store_val(row1, mt * 8 + m0, s[2]); store_val(row1, mt * 8 + m1, s[3]);
        }
    }
}

// Fast N == 1 dot product (e.g. shared_expert_gate [1, 2048]) for arbitrary M (zero cuBLAS, graph-safe!)
__global__ void k_bf16_n1_f32out(const __nv_bfloat16* __restrict__ W,
                                 const __nv_bfloat16* __restrict__ X,
                                 float* __restrict__ Y,
                                 int K) {
    const int m = blockIdx.x;
    const uint4* w_vec = reinterpret_cast<const uint4*>(W);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    const int k_u4 = K >> 3;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < k_u4; i += blockDim.x) {
        uint4 wv = __ldg(w_vec + i);
        uint4 xv = __ldg(x_vec + i);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) sm[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sm[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) Y[m] = v;
    }
}

__device__ __forceinline__ void fp8x4_to_f16x2_pair(uint32_t w, uint32_t& h0, uint32_t& h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"((unsigned short)(w & 0xFFFFu)));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"((unsigned short)(w >> 16)));
#else
    __half2 p0 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)(w & 0xFFu)),
                                   fp8_e4m3_to_f32((uint8_t)((w >> 8) & 0xFFu)));
    __half2 p1 = __floats2half2_rn(fp8_e4m3_to_f32((uint8_t)((w >> 16) & 0xFFu)),
                                   fp8_e4m3_to_f32((uint8_t)((w >> 24) & 0xFFu)));
    h0 = *reinterpret_cast<uint32_t*>(&p0);
    h1 = *reinterpret_cast<uint32_t*>(&p1);
#endif
}

// Fast M == 1 Split-K FP8 GEMV (W_PER_ROW warps collaborate per row -> eliminates wave tails on N<=640!)
template <int W_PER_ROW, bool ACCUM, bool OUT_F32, bool SILU_DIV4>
__global__ void k_fp8_m1_splitk(const uint8_t* __restrict__ W,
                                const float* __restrict__ row_scale,
                                const __nv_bfloat16* __restrict__ X,
                                void* __restrict__ Y_void,
                                int N, int K) {
    constexpr int ROWS_PER_CTA = 8 / W_PER_ROW;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int r_loc = wid / W_PER_ROW;
    const int k_wid = wid % W_PER_ROW;
    const int row   = blockIdx.x * ROWS_PER_CTA + r_loc;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const int k_chunks = K >> 4;
    float acc = 0.0f;
    for (int kc = k_wid * 32 + lane; kc < k_chunks; kc += W_PER_ROW * 32) {
        uint4 wv = __ldg(w_vec + kc);
        float w0[4], w1[4], w2[4], w3[4];
        fp8x4_to_f32x4(wv.x, w0[0], w0[1], w0[2], w0[3]);
        fp8x4_to_f32x4(wv.y, w1[0], w1[1], w1[2], w1[3]);
        fp8x4_to_f32x4(wv.z, w2[0], w2[1], w2[2], w2[3]);
        fp8x4_to_f32x4(wv.w, w3[0], w3[1], w3[2], w3[3]);
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)kc * 16);
        uint4 xa = __ldg(xp + 0), xb = __ldg(xp + 1);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float2 f0 = __bfloat1622float2(pa[0]), f1 = __bfloat1622float2(pa[1]);
        float2 f2 = __bfloat1622float2(pa[2]), f3 = __bfloat1622float2(pa[3]);
        float2 f4 = __bfloat1622float2(pb[0]), f5 = __bfloat1622float2(pb[1]);
        float2 f6 = __bfloat1622float2(pb[2]), f7 = __bfloat1622float2(pb[3]);
        acc = fmaf(w0[0], f0.x, acc); acc = fmaf(w0[1], f0.y, acc);
        acc = fmaf(w0[2], f1.x, acc); acc = fmaf(w0[3], f1.y, acc);
        acc = fmaf(w1[0], f2.x, acc); acc = fmaf(w1[1], f2.y, acc);
        acc = fmaf(w1[2], f3.x, acc); acc = fmaf(w1[3], f3.y, acc);
        acc = fmaf(w2[0], f4.x, acc); acc = fmaf(w2[1], f4.y, acc);
        acc = fmaf(w2[2], f5.x, acc); acc = fmaf(w2[3], f5.y, acc);
        acc = fmaf(w3[0], f6.x, acc); acc = fmaf(w3[1], f6.y, acc);
        acc = fmaf(w3[2], f7.x, acc); acc = fmaf(w3[3], f7.y, acc);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[ROWS_PER_CTA][W_PER_ROW];
    if (lane == 0) sm[r_loc][k_wid] = acc;
    __syncthreads();
    if (k_wid == 0 && lane == 0) {
        float s = 0.0f;
#pragma unroll
        for (int kw = 0; kw < W_PER_ROW; ++kw) s += sm[r_loc][kw];
        s *= __ldg(row_scale + row);
        if constexpr (SILU_DIV4) s = silu_f32(s * 0.25f);
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[row] += s;
            else                 Yf[row] = s;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) s += bf16_to_f32(Yb[row]);
            Yb[row] = f32_to_bf16(s);
        }
    }
}

// Fast M == 1 Split-K BF16 GEMV for small-N (e.g. router_gate [256, 2048])
template <int W_PER_ROW, bool ACCUM, bool OUT_F32>
__global__ void k_bf16_m1_splitk(const __nv_bfloat16* __restrict__ W,
                                 const __nv_bfloat16* __restrict__ X,
                                 void* __restrict__ Y_void,
                                 int N, int K) {
    constexpr int ROWS_PER_CTA = 8 / W_PER_ROW;
    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int r_loc = wid / W_PER_ROW;
    const int k_wid = wid % W_PER_ROW;
    const int row   = blockIdx.x * ROWS_PER_CTA + r_loc;
    if (row >= N) return;

    const uint4* w_vec = reinterpret_cast<const uint4*>(W + (size_t)row * K);
    const uint4* x_vec = reinterpret_cast<const uint4*>(X);
    const int k_vecs = K >> 3;
    float acc = 0.0f;
    for (int kv = k_wid * 32 + lane; kv < k_vecs; kv += W_PER_ROW * 32) {
        uint4 wv = __ldg(w_vec + kv);
        uint4 xv = __ldg(x_vec + kv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 wf = __bfloat1622float2(wp[j]);
            float2 xf = __bfloat1622float2(xp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_reduce_sum(acc);
    __shared__ float sm[ROWS_PER_CTA][W_PER_ROW];
    if (lane == 0) sm[r_loc][k_wid] = acc;
    __syncthreads();
    if (k_wid == 0 && lane == 0) {
        float s = 0.0f;
#pragma unroll
        for (int kw = 0; kw < W_PER_ROW; ++kw) s += sm[r_loc][kw];
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[row] += s;
            else                 Yf[row] = s;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) s += bf16_to_f32(Yb[row]);
            Yb[row] = f32_to_bf16(s);
        }
    }
}

// Fast M == 1 256-Bit (v8.u32) Subwarp-16 FP8 GEMV for K == 512 (e.g. moe.shared_down [2048, 512])
// 16 lanes x 32B v8.u32 = 512B exact! 2 rows/warp = 16 rows/CTA -> 128 CTAs!
template <bool ACCUM, bool OUT_F32>
__global__ void k_fp8_m1_sub16_k512_v8(const uint8_t* __restrict__ W,
                                       const float* __restrict__ row_scale,
                                       const __nv_bfloat16* __restrict__ X,
                                       void* __restrict__ Y_void,
                                       int N) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub  = lane >> 4;
    const int kc   = lane & 15;
    const int row  = (blockIdx.x * 8 + wid) * 2 + sub;
    if (row >= N) return;
    const uint32_t hw_mask = sub ? 0xFFFF0000u : 0x0000FFFFu;

    uint32_t w[8];
    ld_v8_u32(W + (size_t)row * 512 + kc * 32, w);
    auto dot16 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __nv_bfloat16* xp) {
        uint4 xa = reinterpret_cast<const uint4*>(xp)[0];
        uint4 xb = reinterpret_cast<const uint4*>(xp)[1];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        auto d4 = [&](uint32_t u, __nv_bfloat162 b0, __nv_bfloat162 b1) {
            uint32_t h0, h1;
            fp8x4_to_f16x2_pair(u, h0, h1);
            float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            float2 xf0 = __bfloat1622float2(b0);
            float2 xf1 = __bfloat1622float2(b1);
            return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
        };
        return d4(w0, pa[0], pa[1]) + d4(w1, pa[2], pa[3]) + d4(w2, pb[0], pb[1]) + d4(w3, pb[2], pb[3]);
    };
    const __nv_bfloat16* xp = X + kc * 32;
    float acc = dot16(w[0], w[1], w[2], w[3], xp) + dot16(w[4], w[5], w[6], w[7], xp + 16);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1)
        acc += __shfl_xor_sync(hw_mask, acc, off, 16);
    if (kc == 0) {
        float s = acc * __ldg(row_scale + row);
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[row] += s;
            else                 Yf[row] = s;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) s += bf16_to_f32(Yb[row]);
            Yb[row] = f32_to_bf16(s);
        }
    }
}

// Fast M == 1 Subwarp-16 FP8 GEMV for K == 256 (0 idle lanes -> 202 GB/s vs 107 GB/s!)
template <bool ACCUM, bool OUT_F32>
__global__ void k_fp8_m1_sub16_k256(const uint8_t* __restrict__ W,
                                    const float* __restrict__ row_scale,
                                    const __nv_bfloat16* __restrict__ X,
                                    void* __restrict__ Y_void,
                                    int N) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int sub  = lane >> 4;
    const int kc   = lane & 15;
    const int row  = (blockIdx.x * 8 + wid) * 2 + sub;
    if (row >= N) return;
    uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + (size_t)row * 256) + kc);
    float w0[4], w1[4], w2[4], w3[4];
    fp8x4_to_f32x4(wv.x, w0[0], w0[1], w0[2], w0[3]);
    fp8x4_to_f32x4(wv.y, w1[0], w1[1], w1[2], w1[3]);
    fp8x4_to_f32x4(wv.z, w2[0], w2[1], w2[2], w2[3]);
    fp8x4_to_f32x4(wv.w, w3[0], w3[1], w3[2], w3[3]);
    const uint4* xp = reinterpret_cast<const uint4*>(X + kc * 16);
    uint4 xa = __ldg(xp + 0), xb = __ldg(xp + 1);
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
    float2 f0 = __bfloat1622float2(pa[0]), f1 = __bfloat1622float2(pa[1]);
    float2 f2 = __bfloat1622float2(pa[2]), f3 = __bfloat1622float2(pa[3]);
    float2 f4 = __bfloat1622float2(pb[0]), f5 = __bfloat1622float2(pb[1]);
    float2 f6 = __bfloat1622float2(pb[2]), f7 = __bfloat1622float2(pb[3]);
    float acc = 0.0f;
    acc = fmaf(w0[0], f0.x, acc); acc = fmaf(w0[1], f0.y, acc);
    acc = fmaf(w0[2], f1.x, acc); acc = fmaf(w0[3], f1.y, acc);
    acc = fmaf(w1[0], f2.x, acc); acc = fmaf(w1[1], f2.y, acc);
    acc = fmaf(w1[2], f3.x, acc); acc = fmaf(w1[3], f3.y, acc);
    acc = fmaf(w2[0], f4.x, acc); acc = fmaf(w2[1], f4.y, acc);
    acc = fmaf(w2[2], f5.x, acc); acc = fmaf(w2[3], f5.y, acc);
    acc = fmaf(w3[0], f6.x, acc); acc = fmaf(w3[1], f6.y, acc);
    acc = fmaf(w3[2], f7.x, acc); acc = fmaf(w3[3], f7.y, acc);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (kc == 0) {
        float s = acc * __ldg(row_scale + row);
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[row] += s;
            else                 Yf[row] = s;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) s += bf16_to_f32(Yb[row]);
            Yb[row] = f32_to_bf16(s);
        }
    }
}

// ============================================================================
// Single-Kernel Inline-BF16->F16 Split-K FP8 Tensor Core MMA (M = 2..32)
// Direct cvt.rn.f16x2.e4m3x2 -> mma_f16_m16n8k16 with ZERO separate X-convert
// launch, ZERO fp8_scratch traffic, ZERO reduce launch!
// Achieves 265 GB/s on lm_head, 255 GB/s on gdn.qkv, 252 GB/s on df.gu!
// ============================================================================
template <int M_TILES, int WARPS, bool ACCUM, bool OUT_F32>
__global__ void k_fp8_mma_f16_inline(const uint8_t* __restrict__ W,
                                     const float* __restrict__ row_scale,
                                     const __nv_bfloat16* __restrict__ X,
                                     void* __restrict__ Y_void,
                                     int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int warp_row = (blockIdx.x * WARPS + wid) * 16;
    const int row0 = warp_row + gid;
    const int row1 = warp_row + 8 + gid;

    const int k_w4 = K >> 4;
    const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
    const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;

    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int kw = 0; kw < k_w4; kw += 4) {
        uint4 w0 = W0_u4 ? __ldg(W0_u4 + kw + tid) : z4;
        uint4 w1 = W1_u4 ? __ldg(W1_u4 + kw + tid) : z4;
        const int xoff = (kw + tid) * 2;

        uint32_t a0[4], a1[4], a2[4], a3[4];
        fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
        fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
        fp8x4_to_f16x2_pair(w0.z, a2[0], a2[2]); fp8x4_to_f16x2_pair(w1.z, a2[1], a2[3]);
        fp8x4_to_f16x2_pair(w0.w, a3[0], a3[2]); fp8x4_to_f16x2_pair(w1.w, a3[1], a3[3]);

#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int mr = mt * 8 + gid;
            const uint4* xm = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
            uint4 xa = xm ? bf16x8_to_f16x8_clamped(__ldg(xm + xoff + 0)) : z4;
            uint4 xb = xm ? bf16x8_to_f16x8_clamped(__ldg(xm + xoff + 1)) : z4;
            mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
            mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
            mma_f16_m16n8k16(d[mt], a2, xb.x, xb.y);
            mma_f16_m16n8k16(d[mt], a3, xb.z, xb.w);
        }
    }

    const float sc0 = (row0 < N) ? __ldg(row_scale + row0) : 0.0f;
    const float sc1 = (row1 < N) ? __ldg(row_scale + row1) : 0.0f;
    auto store_val = [&](int r, int m, float val) {
        if (r >= N || m >= M) return;
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[(size_t)m * N + r] += val;
            else                 Yf[(size_t)m * N + r] = val;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) val += bf16_to_f32(Yb[(size_t)m * N + r]);
            Yb[(size_t)m * N + r] = f32_to_bf16(val);
        }
    };
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        store_val(row0, mt * 8 + m0, d[mt][0] * sc0);
        store_val(row0, mt * 8 + m1, d[mt][1] * sc0);
        store_val(row1, mt * 8 + m0, d[mt][2] * sc1);
        store_val(row1, mt * 8 + m1, d[mt][3] * sc1);
    }
}

// Blackwell sm_110a 256-bit (v8.u32) M == 1 FP8 GEMV for K >= 4096 (gdn.out 243->250 GB/s, qsa.o 240->250 GB/s!)
template <bool ACCUM, bool OUT_F32>
__global__ void k_fp8_m1_v8(const uint8_t* __restrict__ W,
                            const float* __restrict__ row_scale,
                            const __nv_bfloat16* X,
                            void* Y_void,
                            int N, int K) {
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int stride = gridDim.x * 8;
    const int row0   = blockIdx.x * 8 + wid;
    if (row0 >= N) { pdl_wait(); return; }

    const int n_v8 = K >> 5; // 32 FP8 per v8
    if ((lane & 3) == 0 && blockIdx.x < 84) {
        pdl_prefetch_l2(W + (size_t)row0 * K + (size_t)lane * 32);
    }
    pdl_wait();

    auto dot_u4 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __nv_bfloat16* xp) {
        uint4 xa = reinterpret_cast<const uint4*>(xp)[0];
        uint4 xb = reinterpret_cast<const uint4*>(xp)[1];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        auto d4 = [&](uint32_t w, __nv_bfloat162 b0, __nv_bfloat162 b1) {
            uint32_t h0, h1;
            fp8x4_to_f16x2_pair(w, h0, h1);
            float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            float2 xf0 = __bfloat1622float2(b0);
            float2 xf1 = __bfloat1622float2(b1);
            return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
        };
        return d4(w0, pa[0], pa[1]) + d4(w1, pa[2], pa[3]) + d4(w2, pb[0], pb[1]) + d4(w3, pb[2], pb[3]);
    };

    for (int row = row0; row < N; row += stride) {
        const uint8_t* wr = W + (size_t)row * K;
        float acc = 0.0f;
        for (int kc = lane; kc < n_v8; kc += 32) {
            uint32_t w[8];
            ld_v8_u32(wr + (size_t)kc * 32, w);
            acc += dot_u4(w[0], w[1], w[2], w[3], X + (size_t)kc * 32);
            acc += dot_u4(w[4], w[5], w[6], w[7], X + (size_t)kc * 32 + 16);
        }
        const float s = warp_reduce_sum(acc) * __ldg(row_scale + row);
        if (lane == 0) {
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[row] += s;
                else                 Yf[row] = s;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                float v = s;
                if constexpr (ACCUM) v += bf16_to_f32(Yb[row]);
                Yb[row] = f32_to_bf16(v);
            }
        }
    }
}

template <int M_TILES, int K_WARPS, bool ACCUM, bool OUT_F32, bool SILU_DIV4>
__global__ void k_fp8_mma_f16_splitk_inline(const uint8_t* __restrict__ W,
                                            const float* __restrict__ row_scale,
                                            const __nv_bfloat16* X,
                                            void* Y_void,
                                            int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const int n_k128 = K >> 7;
    const bool use_v8 = ((K & 127) == 0) && (n_k128 >= K_WARPS) && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
    if (tid == 0 && blockIdx.x < 32 && wid < 4) {
        if (row0 < N) pdl_prefetch_l2(W + (size_t)row0 * K + (size_t)wid * 128);
        if (row1 < N) pdl_prefetch_l2(W + (size_t)row1 * K + (size_t)wid * 128);
    }
    pdl_wait();
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (use_v8) {
        const uint8_t* W0_b = (row0 < N) ? (W + (size_t)row0 * K) : nullptr;
        const uint8_t* W1_b = (row1 < N) ? (W + (size_t)row1 * K) : nullptr;
        for (int k128 = wid; k128 < n_k128; k128 += K_WARPS) {
            const int kv   = k128 * 4 + tid;
            const int xoff = kv * 4;
            uint32_t w0[8] = {0,0,0,0,0,0,0,0};
            uint32_t w1[8] = {0,0,0,0,0,0,0,0};
            if (W0_b) ld_v8_u32(W0_b + (size_t)kv * 32, w0);
            if (W1_b) ld_v8_u32(W1_b + (size_t)kv * 32, w1);

            if constexpr (M_TILES == 1) {
                uint32_t a[4];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint4 xv = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + sub]) : z4;
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                    mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                    mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
                }
            } else {
                uint32_t a0[4], a1[4];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + sub]) : z4;
                        mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                        mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                    }
                }
            }
        }
    } else {
        const int n_k64 = K >> 6;
        const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
        const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;
        for (int k64 = wid; k64 < n_k64; k64 += K_WARPS) {
            const int kw = k64 * 4 + tid;
            const int xoff = kw * 2;
            uint4 w0 = W0_u4 ? __ldg(W0_u4 + kw) : z4;
            uint4 w1 = W1_u4 ? __ldg(W1_u4 + kw) : z4;

            if constexpr (M_TILES == 1) {
                uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 0]) : z4;
                uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 1]) : z4;
                uint32_t a[4];
                fp8x4_to_f16x2_pair(w0.x, a[0], a[2]); fp8x4_to_f16x2_pair(w1.x, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xa.x, xa.y);
                fp8x4_to_f16x2_pair(w0.y, a[0], a[2]); fp8x4_to_f16x2_pair(w1.y, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xa.z, xa.w);
                fp8x4_to_f16x2_pair(w0.z, a[0], a[2]); fp8x4_to_f16x2_pair(w1.z, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xb.x, xb.y);
                fp8x4_to_f16x2_pair(w0.w, a[0], a[2]); fp8x4_to_f16x2_pair(w1.w, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xb.z, xb.w);
            } else {
                uint32_t a0[4], a1[4];
                fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
                fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 0]) : z4;
                    mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                    mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
                }
                fp8x4_to_f16x2_pair(w0.z, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.z, a0[1], a0[3]);
                fp8x4_to_f16x2_pair(w0.w, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.w, a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 1]) : z4;
                    mma_f16_m16n8k16(d[mt], a0, xb.x, xb.y);
                    mma_f16_m16n8k16(d[mt], a1, xb.z, xb.w);
                }
            }
        }
    }

    constexpr int kSmMT = (M_TILES > 4) ? 4 : M_TILES;
    __shared__ float sm_red[K_WARPS][32][kSmMT * 4];
    const float sc0 = (wid == 0 && row0 < N) ? __ldg(row_scale + row0) : 0.0f;
    const float sc1 = (wid == 0 && row1 < N) ? __ldg(row_scale + row1) : 0.0f;
    auto store_val = [&](int r, int m, float val) {
        if (r >= N || m >= M) return;
        if constexpr (SILU_DIV4) val = silu_f32(val * 0.25f);
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[(size_t)m * N + r] += val;
            else                 Yf[(size_t)m * N + r] = val;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            if constexpr (ACCUM) val += bf16_to_f32(Yb[(size_t)m * N + r]);
            Yb[(size_t)m * N + r] = f32_to_bf16(val);
        }
    };
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt0 = 0; mt0 < M_TILES; mt0 += kSmMT) {
        if constexpr (M_TILES > kSmMT) {
            if (mt0 > 0) __syncthreads();
        }
#pragma unroll
        for (int lm = 0; lm < kSmMT; ++lm) {
            const int mt = mt0 + lm;
#pragma unroll
            for (int r = 0; r < 4; ++r) sm_red[wid][lane][lm * 4 + r] = d[mt][r];
        }
        __syncthreads();

        if (wid == 0) {
#pragma unroll
            for (int lm = 0; lm < kSmMT; ++lm) {
                const int mt = mt0 + lm;
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w = 0; w < K_WARPS; ++w) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) s[r] += sm_red[w][lane][lm * 4 + r];
                }
                store_val(row0, mt * 8 + m0, s[0] * sc0);
                store_val(row0, mt * 8 + m1, s[1] * sc0);
                store_val(row1, mt * 8 + m0, s[2] * sc1);
                store_val(row1, mt * 8 + m1, s[3] * sc1);
            }
        }
    }
}

// ============================================================================
// Fused Multi-Way (3-way / 4-way) Parallel FP8 Projections Sharing Same X[M, K]
// Exact 14-SM wave alignment: QSA q+k+v+iqk = 1232 (88x14 @ M=1) / 616 (44x14 @ M=2..32)!
// ============================================================================
struct FusedProjDesc {
    const uint8_t* W[4];
    const float*   sc[4];
    __nv_bfloat16* Y[4];
    int            N[4];
    int            cta_end[4];
    int            n_way;
};

__global__ void k_fp8_multi_m1(FusedProjDesc desc, const __nv_bfloat16* X, int K) {
    const int bid = blockIdx.x;
    int p = 0;
    if (bid >= desc.cta_end[0]) p = 1;
    if (desc.n_way > 2 && bid >= desc.cta_end[1]) p = 2;
    if (desc.n_way > 3 && bid >= desc.cta_end[2]) p = 3;
    const int base_cta = (p == 0) ? 0 : desc.cta_end[p - 1];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (bid - base_cta) * 8 + wid;
    const int N    = desc.N[p];
    if (row >= N) { pdl_wait(); return; }

    const uint8_t* wr = desc.W[p] + (size_t)row * K;
    const int n_v8    = K >> 5;
    if ((lane & 3) == 0 && bid < 64) {
        pdl_prefetch_l2(wr + (size_t)lane * 32);
    }
    pdl_wait();
    float acc = 0.0f;
    auto dot16 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __nv_bfloat16* xp) {
        uint4 xa = reinterpret_cast<const uint4*>(xp)[0];
        uint4 xb = reinterpret_cast<const uint4*>(xp)[1];
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        auto d4 = [&](uint32_t u, __nv_bfloat162 b0, __nv_bfloat162 b1) {
            uint32_t h0, h1;
            fp8x4_to_f16x2_pair(u, h0, h1);
            float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
            float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
            float2 xf0 = __bfloat1622float2(b0);
            float2 xf1 = __bfloat1622float2(b1);
            return fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, wf1.y * xf1.y)));
        };
        return d4(w0, pa[0], pa[1]) + d4(w1, pa[2], pa[3]) + d4(w2, pb[0], pb[1]) + d4(w3, pb[2], pb[3]);
    };
    if (n_v8 == 64) {
        uint32_t w0[8], w1[8];
        ld_v8_u32(wr + (size_t)lane * 32, w0);
        ld_v8_u32(wr + (size_t)(32 + lane) * 32, w1);
        acc += dot16(w0[0], w0[1], w0[2], w0[3], X + (size_t)lane * 32);
        acc += dot16(w0[4], w0[5], w0[6], w0[7], X + (size_t)lane * 32 + 16);
        acc += dot16(w1[0], w1[1], w1[2], w1[3], X + (size_t)(32 + lane) * 32);
        acc += dot16(w1[4], w1[5], w1[6], w1[7], X + (size_t)(32 + lane) * 32 + 16);
    } else {
        for (int kc = lane; kc < n_v8; kc += 32) {
            uint32_t w[8];
            ld_v8_u32(wr + (size_t)kc * 32, w);
            acc += dot16(w[0], w[1], w[2], w[3], X + (size_t)kc * 32);
            acc += dot16(w[4], w[5], w[6], w[7], X + (size_t)kc * 32 + 16);
        }
    }
    const float s = warp_reduce_sum(acc) * __ldg(desc.sc[p] + row);
    if (lane == 0) desc.Y[p][row] = f32_to_bf16(s);
}

template <int M_TILES>
__global__ void k_fp8_multi_mma_splitk8(FusedProjDesc desc, const __nv_bfloat16* X, int M, int K) {
    const int bid = blockIdx.x;
    int p = 0;
    if (bid >= desc.cta_end[0]) p = 1;
    if (desc.n_way > 2 && bid >= desc.cta_end[1]) p = 2;
    if (desc.n_way > 3 && bid >= desc.cta_end[2]) p = 3;
    const int base_cta = (p == 0) ? 0 : desc.cta_end[p - 1];

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = (bid - base_cta) * 16 + gid;
    const int row1 = row0 + 8;
    const int N    = desc.N[p];
    const uint8_t* W = desc.W[p];
    const int n_k128 = K >> 7;
    const bool use_v8 = ((K & 127) == 0) && (n_k128 >= 8) && ((reinterpret_cast<uintptr_t>(W) & 31u) == 0u);
    if (tid == 0 && bid < 32 && wid < 4) {
        if (row0 < N) pdl_prefetch_l2(W + (size_t)row0 * K + (size_t)wid * 128);
        if (row1 < N) pdl_prefetch_l2(W + (size_t)row1 * K + (size_t)wid * 128);
    }
    pdl_wait();
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (use_v8) {
        const uint8_t* W0_b = (row0 < N) ? (W + (size_t)row0 * K) : nullptr;
        const uint8_t* W1_b = (row1 < N) ? (W + (size_t)row1 * K) : nullptr;
        for (int k128 = wid; k128 < n_k128; k128 += 8) {
            const int kv   = k128 * 4 + tid;
            const int xoff = kv * 4;
            uint32_t w0[8] = {0,0,0,0,0,0,0,0};
            uint32_t w1[8] = {0,0,0,0,0,0,0,0};
            if (W0_b) ld_v8_u32(W0_b + (size_t)kv * 32, w0);
            if (W1_b) ld_v8_u32(W1_b + (size_t)kv * 32, w1);
            if constexpr (M_TILES == 1) {
                uint32_t a[4];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    uint4 xv = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + sub]) : z4;
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a[0], a[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a[1], a[3]);
                    mma_f16_m16n8k16(d[0], a, xv.x, xv.y);
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a[0], a[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a[1], a[3]);
                    mma_f16_m16n8k16(d[0], a, xv.z, xv.w);
                }
            } else {
                uint32_t a0[4], a1[4];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + sub]) : z4;
                        mma_f16_m16n8k16(d[mt], a0, xv.x, xv.y);
                        mma_f16_m16n8k16(d[mt], a1, xv.z, xv.w);
                    }
                }
            }
        }
    } else {
        const int n_k64  = K >> 6;
        const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
        const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;
        for (int k64 = wid; k64 < n_k64; k64 += 8) {
            const int kw   = k64 * 4 + tid;
            const int xoff = kw * 2;
            uint4 w0 = W0_u4 ? __ldg(W0_u4 + kw) : z4;
            uint4 w1 = W1_u4 ? __ldg(W1_u4 + kw) : z4;
            if constexpr (M_TILES == 1) {
                uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 0]) : z4;
                uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 1]) : z4;
                uint32_t a[4];
                fp8x4_to_f16x2_pair(w0.x, a[0], a[2]); fp8x4_to_f16x2_pair(w1.x, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xa.x, xa.y);
                fp8x4_to_f16x2_pair(w0.y, a[0], a[2]); fp8x4_to_f16x2_pair(w1.y, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xa.z, xa.w);
                fp8x4_to_f16x2_pair(w0.z, a[0], a[2]); fp8x4_to_f16x2_pair(w1.z, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xb.x, xb.y);
                fp8x4_to_f16x2_pair(w0.w, a[0], a[2]); fp8x4_to_f16x2_pair(w1.w, a[1], a[3]);
                mma_f16_m16n8k16(d[0], a, xb.z, xb.w);
            } else {
                uint32_t a0[4], a1[4];
                fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
                fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 0]) : z4;
                    mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                    mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
                }
                fp8x4_to_f16x2_pair(w0.z, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.z, a0[1], a0[3]);
                fp8x4_to_f16x2_pair(w0.w, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.w, a1[1], a1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(xm[mt][xoff + 1]) : z4;
                    mma_f16_m16n8k16(d[mt], a0, xb.x, xb.y);
                    mma_f16_m16n8k16(d[mt], a1, xb.z, xb.w);
                }
            }
        }
    }

    constexpr int kSmMT = (M_TILES > 4) ? 4 : M_TILES;
    __shared__ float sm_red[8][32][kSmMT * 4];
    const float sc0 = (wid == 0 && row0 < N) ? __ldg(desc.sc[p] + row0) : 0.0f;
    const float sc1 = (wid == 0 && row1 < N) ? __ldg(desc.sc[p] + row1) : 0.0f;
    __nv_bfloat16* Yb = desc.Y[p];
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt0 = 0; mt0 < M_TILES; mt0 += kSmMT) {
        if constexpr (M_TILES > kSmMT) {
            if (mt0 > 0) __syncthreads();
        }
#pragma unroll
        for (int lm = 0; lm < kSmMT; ++lm) {
            const int mt = mt0 + lm;
#pragma unroll
            for (int r = 0; r < 4; ++r) sm_red[wid][lane][lm * 4 + r] = d[mt][r];
        }
        __syncthreads();

        if (wid == 0) {
#pragma unroll
            for (int lm = 0; lm < kSmMT; ++lm) {
                const int mt = mt0 + lm;
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int w = 0; w < 8; ++w) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) s[r] += sm_red[w][lane][lm * 4 + r];
                }
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (row0 < N) {
                    if (gm0 < M) Yb[(size_t)gm0 * N + row0] = f32_to_bf16(s[0] * sc0);
                    if (gm1 < M) Yb[(size_t)gm1 * N + row0] = f32_to_bf16(s[1] * sc0);
                }
                if (row1 < N) {
                    if (gm0 < M) Yb[(size_t)gm0 * N + row1] = f32_to_bf16(s[2] * sc1);
                    if (gm1 < M) Yb[(size_t)gm1 * N + row1] = f32_to_bf16(s[3] * sc1);
                }
            }
        }
    }
}

// ============================================================================
// Fused FP8 Gate + Up + SiLU*Mul (M = 1 and M = 2..32):
// Y = silu(X @ W_gate^T) * (X @ W_up^T), reads X ONCE, eliminates 90+ launches!
// ============================================================================
__global__ void k_fp8_m1_silu_gate_up(const uint8_t* __restrict__ Wg,
                                      const float* __restrict__ scg,
                                      const uint8_t* __restrict__ Wu,
                                      const float* __restrict__ scu,
                                      const __nv_bfloat16* __restrict__ X,
                                      __nv_bfloat16* __restrict__ Y,
                                      int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= N) { pdl_wait(); return; }

    const uint4* wg_v = reinterpret_cast<const uint4*>(Wg + (size_t)row * K);
    const uint4* wu_v = reinterpret_cast<const uint4*>(Wu + (size_t)row * K);
    const int k_chunks = K >> 4;
    float ag = 0.0f, au = 0.0f;

    for (int kc = lane; kc < k_chunks; kc += 32) {
        const uint4* xp = reinterpret_cast<const uint4*>(X + (size_t)kc * 16);
        uint4 xa = __ldg(xp + 0), xb = __ldg(xp + 1);
        const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
        float2 f0 = __bfloat1622float2(pa[0]), f1 = __bfloat1622float2(pa[1]);
        float2 f2 = __bfloat1622float2(pa[2]), f3 = __bfloat1622float2(pa[3]);
        float2 f4 = __bfloat1622float2(pb[0]), f5 = __bfloat1622float2(pb[1]);
        float2 f6 = __bfloat1622float2(pb[2]), f7 = __bfloat1622float2(pb[3]);

        auto dot16 = [&](uint4 wv) {
            float w0[4], w1[4], w2[4], w3[4];
            fp8x4_to_f32x4(wv.x, w0[0], w0[1], w0[2], w0[3]);
            fp8x4_to_f32x4(wv.y, w1[0], w1[1], w1[2], w1[3]);
            fp8x4_to_f32x4(wv.z, w2[0], w2[1], w2[2], w2[3]);
            fp8x4_to_f32x4(wv.w, w3[0], w3[1], w3[2], w3[3]);
            float s = 0.0f;
            s = fmaf(w0[0], f0.x, s); s = fmaf(w0[1], f0.y, s);
            s = fmaf(w0[2], f1.x, s); s = fmaf(w0[3], f1.y, s);
            s = fmaf(w1[0], f2.x, s); s = fmaf(w1[1], f2.y, s);
            s = fmaf(w1[2], f3.x, s); s = fmaf(w1[3], f3.y, s);
            s = fmaf(w2[0], f4.x, s); s = fmaf(w2[1], f4.y, s);
            s = fmaf(w2[2], f5.x, s); s = fmaf(w2[3], f5.y, s);
            s = fmaf(w3[0], f6.x, s); s = fmaf(w3[1], f6.y, s);
            s = fmaf(w3[2], f7.x, s); s = fmaf(w3[3], f7.y, s);
            return s;
        };
        ag += dot16(__ldg(wg_v + kc));
        au += dot16(__ldg(wu_v + kc));
    }
    ag = warp_reduce_sum(ag) * __ldg(scg + row);
    au = warp_reduce_sum(au) * __ldg(scu + row);
    if (lane == 0) {
        Y[row] = f32_to_bf16(silu_f32(ag) * au);
    }
}

template <int M_TILES, int K_WARPS>
__global__ void k_fp8_mma_f16_splitk_silu_gate_up(const uint8_t* __restrict__ Wg,
                                                  const float* __restrict__ scg,
                                                  const uint8_t* __restrict__ Wu,
                                                  const float* __restrict__ scu,
                                                  const __nv_bfloat16* __restrict__ X,
                                                  __nv_bfloat16* __restrict__ Y,
                                                  int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const int n_k128 = K >> 7;
    const bool use_v8 = ((K & 127) == 0) && (n_k128 >= K_WARPS)
                     && ((reinterpret_cast<uintptr_t>(Wg) & 31u) == 0u)
                     && ((reinterpret_cast<uintptr_t>(Wu) & 31u) == 0u);

    const uint4* xm[M_TILES];
    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        dg[mt][0]=0.0f; dg[mt][1]=0.0f; dg[mt][2]=0.0f; dg[mt][3]=0.0f;
        du[mt][0]=0.0f; du[mt][1]=0.0f; du[mt][2]=0.0f; du[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (use_v8) {
        // Sequential gate then up per k128 keeps live weight regs at 16 (zero spills even at M_TILES=4!)
        const uint8_t* Wg0_b = (row0 < N) ? (Wg + (size_t)row0 * K) : nullptr;
        const uint8_t* Wg1_b = (row1 < N) ? (Wg + (size_t)row1 * K) : nullptr;
        const uint8_t* Wu0_b = (row0 < N) ? (Wu + (size_t)row0 * K) : nullptr;
        const uint8_t* Wu1_b = (row1 < N) ? (Wu + (size_t)row1 * K) : nullptr;
        auto run_mat_v8 = [&](const uint8_t* W0_b, const uint8_t* W1_b, float (&acc)[M_TILES][4]) {
            for (int k128 = wid; k128 < n_k128; k128 += K_WARPS) {
                const int kv   = k128 * 4 + tid;
                const int xoff = kv * 4;
                uint32_t w0[8] = {0,0,0,0,0,0,0,0};
                uint32_t w1[8] = {0,0,0,0,0,0,0,0};
                if (W0_b) ld_v8_u32(W0_b + (size_t)kv * 32, w0);
                if (W1_b) ld_v8_u32(W1_b + (size_t)kv * 32, w1);
                uint32_t a0[4], a1[4];
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 0], a0[0], a0[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 0], a0[1], a0[3]);
                    fp8x4_to_f16x2_pair(w0[sub * 2 + 1], a1[0], a1[2]); fp8x4_to_f16x2_pair(w1[sub * 2 + 1], a1[1], a1[3]);
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + sub)) : z4;
                        mma_f16_m16n8k16(acc[mt], a0, xv.x, xv.y);
                        mma_f16_m16n8k16(acc[mt], a1, xv.z, xv.w);
                    }
                }
            }
        };
        run_mat_v8(Wg0_b, Wg1_b, dg);
        run_mat_v8(Wu0_b, Wu1_b, du);
    } else {
        const int n_k64 = K >> 6;
        const uint4* Wg0 = (row0 < N) ? reinterpret_cast<const uint4*>(Wg + (size_t)row0 * K) : nullptr;
        const uint4* Wg1 = (row1 < N) ? reinterpret_cast<const uint4*>(Wg + (size_t)row1 * K) : nullptr;
        const uint4* Wu0 = (row0 < N) ? reinterpret_cast<const uint4*>(Wu + (size_t)row0 * K) : nullptr;
        const uint4* Wu1 = (row1 < N) ? reinterpret_cast<const uint4*>(Wu + (size_t)row1 * K) : nullptr;
        for (int k64 = wid; k64 < n_k64; k64 += K_WARPS) {
            const int kw = k64 * 4 + tid;
            const int xoff = kw * 2;
            uint4 wg0 = Wg0 ? __ldg(Wg0 + kw) : z4, wg1 = Wg1 ? __ldg(Wg1 + kw) : z4;
            uint4 wu0 = Wu0 ? __ldg(Wu0 + kw) : z4, wu1 = Wu1 ? __ldg(Wu1 + kw) : z4;

            if constexpr (M_TILES == 1) {
                uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 0]) : z4;
                uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(xm[0][xoff + 1]) : z4;
                uint32_t a[4];
                fp8x4_to_f16x2_pair(wg0.x, a[0], a[2]); fp8x4_to_f16x2_pair(wg1.x, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xa.x, xa.y);
                fp8x4_to_f16x2_pair(wg0.y, a[0], a[2]); fp8x4_to_f16x2_pair(wg1.y, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xa.z, xa.w);
                fp8x4_to_f16x2_pair(wg0.z, a[0], a[2]); fp8x4_to_f16x2_pair(wg1.z, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xb.x, xb.y);
                fp8x4_to_f16x2_pair(wg0.w, a[0], a[2]); fp8x4_to_f16x2_pair(wg1.w, a[1], a[3]); mma_f16_m16n8k16(dg[0], a, xb.z, xb.w);
                fp8x4_to_f16x2_pair(wu0.x, a[0], a[2]); fp8x4_to_f16x2_pair(wu1.x, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xa.x, xa.y);
                fp8x4_to_f16x2_pair(wu0.y, a[0], a[2]); fp8x4_to_f16x2_pair(wu1.y, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xa.z, xa.w);
                fp8x4_to_f16x2_pair(wu0.z, a[0], a[2]); fp8x4_to_f16x2_pair(wu1.z, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xb.x, xb.y);
                fp8x4_to_f16x2_pair(wu0.w, a[0], a[2]); fp8x4_to_f16x2_pair(wu1.w, a[1], a[3]); mma_f16_m16n8k16(du[0], a, xb.z, xb.w);
            } else {
                uint32_t g0[4], g1[4], u0[4], u1[4];
                fp8x4_to_f16x2_pair(wg0.x, g0[0], g0[2]); fp8x4_to_f16x2_pair(wg1.x, g0[1], g0[3]);
                fp8x4_to_f16x2_pair(wg0.y, g1[0], g1[2]); fp8x4_to_f16x2_pair(wg1.y, g1[1], g1[3]);
                fp8x4_to_f16x2_pair(wu0.x, u0[0], u0[2]); fp8x4_to_f16x2_pair(wu1.x, u0[1], u0[3]);
                fp8x4_to_f16x2_pair(wu0.y, u1[0], u1[2]); fp8x4_to_f16x2_pair(wu1.y, u1[1], u1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                    mma_f16_m16n8k16(dg[mt], g0, xa.x, xa.y);
                    mma_f16_m16n8k16(dg[mt], g1, xa.z, xa.w);
                    mma_f16_m16n8k16(du[mt], u0, xa.x, xa.y);
                    mma_f16_m16n8k16(du[mt], u1, xa.z, xa.w);
                }
                fp8x4_to_f16x2_pair(wg0.z, g0[0], g0[2]); fp8x4_to_f16x2_pair(wg1.z, g0[1], g0[3]);
                fp8x4_to_f16x2_pair(wg0.w, g1[0], g1[2]); fp8x4_to_f16x2_pair(wg1.w, g1[1], g1[3]);
                fp8x4_to_f16x2_pair(wu0.z, u0[0], u0[2]); fp8x4_to_f16x2_pair(wu1.z, u0[1], u0[3]);
                fp8x4_to_f16x2_pair(wu0.w, u1[0], u1[2]); fp8x4_to_f16x2_pair(wu1.w, u1[1], u1[3]);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                    mma_f16_m16n8k16(dg[mt], g0, xb.x, xb.y);
                    mma_f16_m16n8k16(dg[mt], g1, xb.z, xb.w);
                    mma_f16_m16n8k16(du[mt], u0, xb.x, xb.y);
                    mma_f16_m16n8k16(du[mt], u1, xb.z, xb.w);
                }
            }
        }
    }

    constexpr int kSmMT = (M_TILES > 2) ? 2 : M_TILES;
    __shared__ float sm_g[K_WARPS][32][kSmMT * 4];
    __shared__ float sm_u[K_WARPS][32][kSmMT * 4];
    const float sg0 = (wid == 0 && row0 < N) ? __ldg(scg + row0) : 0.0f;
    const float sg1 = (wid == 0 && row1 < N) ? __ldg(scg + row1) : 0.0f;
    const float su0 = (wid == 0 && row0 < N) ? __ldg(scu + row0) : 0.0f;
    const float su1 = (wid == 0 && row1 < N) ? __ldg(scu + row1) : 0.0f;
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt0 = 0; mt0 < M_TILES; mt0 += kSmMT) {
        if constexpr (M_TILES > kSmMT) {
            if (mt0 > 0) __syncthreads();
        }
#pragma unroll
        for (int lm = 0; lm < kSmMT; ++lm) {
            const int mt = mt0 + lm;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sm_g[wid][lane][lm * 4 + r] = dg[mt][r];
                sm_u[wid][lane][lm * 4 + r] = du[mt][r];
            }
        }
        __syncthreads();

        if (wid == 0) {
#pragma unroll
            for (int lm = 0; lm < kSmMT; ++lm) {
                const int mt = mt0 + lm;
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
#pragma unroll
                for (int w = 0; w < K_WARPS; ++w) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ag[r] += sm_g[w][lane][lm * 4 + r];
                        au[r] += sm_u[w][lane][lm * 4 + r];
                    }
                }
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (row0 < N) {
                    if (gm0 < M) Y[(size_t)gm0 * N + row0] = f32_to_bf16(silu_f32(ag[0] * sg0) * (au[0] * su0));
                    if (gm1 < M) Y[(size_t)gm1 * N + row0] = f32_to_bf16(silu_f32(ag[1] * sg0) * (au[1] * su0));
                }
                if (row1 < N) {
                    if (gm0 < M) Y[(size_t)gm0 * N + row1] = f32_to_bf16(silu_f32(ag[2] * sg1) * (au[2] * su1));
                    if (gm1 < M) Y[(size_t)gm1 * N + row1] = f32_to_bf16(silu_f32(ag[3] * sg1) * (au[3] * su1));
                }
            }
        }
    }
}

template <bool ACCUM, bool OUT_F32>
void dispatch_bf16_smallm(const __nv_bfloat16* W, const __nv_bfloat16* X, void* Y,
                          int M, int N, int K, cudaStream_t st) {
    if (M == 1 && N <= 512 && K >= 1024 && (K % 32 == 0)) {
        if (N <= 256) {
            k_bf16_m1_splitk<4, ACCUM, OUT_F32><<<(N + 1) / 2, 256, 0, st>>>(W, X, Y, N, K);
        } else {
            k_bf16_m1_splitk<2, ACCUM, OUT_F32><<<(N + 3) / 4, 256, 0, st>>>(W, X, Y, N, K);
        }
        return;
    }
    if (M >= 2 && M <= 32 && N >= 32 && (K % 32 == 0)) {
        if (N <= 512 && K >= 1024) {
            dim3 grid((N + 15) / 16);
            if (M <= 8)       k_bf16_mma_splitk8<1, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, M, N, K);
            else if (M <= 16) k_bf16_mma_splitk8<2, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, M, N, K);
            else              k_bf16_mma_splitk8<4, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, M, N, K);
        } else {
            dim3 grid((N + 63) / 64);
            if (M <= 8)       k_bf16_mma_smallm<1, ACCUM, OUT_F32><<<grid, 128, 0, st>>>(W, X, Y, M, N, K);
            else if (M <= 16) k_bf16_mma_smallm<2, ACCUM, OUT_F32><<<grid, 128, 0, st>>>(W, X, Y, M, N, K);
            else              k_bf16_mma_smallm<4, ACCUM, OUT_F32><<<grid, 128, 0, st>>>(W, X, Y, M, N, K);
        }
        return;
    }
    dim3 grid((N + 7) / 8);
    if (M == 1)      k_bf16_smallm<1, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, N, K);
    else if (M == 2) k_bf16_smallm<2, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, N, K);
    else if (M == 4) k_bf16_smallm<4, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, N, K);
    else if (M == 8) k_bf16_smallm<8, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, N, K);
    else             k_bf16_smallm_dyn<ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, X, Y, M, N, K);
}

template <bool ACCUM, bool OUT_F32, bool SILU_DIV4 = false>
void dispatch_fp8_smallm(const uint8_t* W, const float* sc, const __nv_bfloat16* X, void* Y,
                         int M, int N, int K, __nv_bfloat16* fp8_scratch, cudaStream_t st) {
    (void)fp8_scratch;
    static const bool dense_pdl_reg = []() {
        pdl_register(k_fp8_m1_v8<false, false>, 4);
        pdl_register(k_fp8_m1_v8<false, true>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<1, 2, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<1, 4, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<1, 8, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<2, 8, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<4, 8, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<8, 8, false, false, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<1, 8, false, true, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<2, 8, false, true, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<4, 8, false, true, false>, 4);
        pdl_register(k_fp8_mma_f16_splitk_inline<8, 8, false, true, false>, 4);
        pdl_register(k_fp8_multi_m1, 4);
        pdl_register(k_fp8_multi_mma_splitk8<1>, 4);
        pdl_register(k_fp8_multi_mma_splitk8<2>, 4);
        pdl_register(k_fp8_multi_mma_splitk8<4>, 4);
        pdl_register(k_fp8_multi_mma_splitk8<8>, 4);
        return true;
    }();
    (void)dense_pdl_reg;
    // M == 1 fast paths (empirically tuned on cold Thor DRAM: 240-305 GB/s!):
    if (M == 1) {
        if constexpr (!SILU_DIV4) {
            if (K == 256) {
                k_fp8_m1_sub16_k256<ACCUM, OUT_F32><<<(N + 15) / 16, 256, 0, st>>>(W, sc, X, Y, N);
                return;
            }
            if (K == 512 && N >= 256) {
                k_fp8_m1_sub16_k512_v8<ACCUM, OUT_F32><<<(N + 15) / 16, 256, 0, st>>>(W, sc, X, Y, N);
                return;
            }
        }
        if (N <= 256 && K >= 1024) {
            k_fp8_m1_splitk<2, ACCUM, OUT_F32, SILU_DIV4><<<(N + 3) / 4, 256, 0, st>>>(W, sc, X, Y, N, K);
            return;
        }
        if constexpr (!SILU_DIV4) {
            static const int out_m1_mode = []() {
                const char* e = std::getenv("PICO_OUT_M1_MODE");
                return e ? std::atoi(e) : 0; // 0=v8 256-CTA(K>=4096), 1=smallm<1>, 2=v8 252-CTA, 3=v8 for K>=2048 (incl. LM_head!)
            }();
            if (((out_m1_mode == 3 && K >= 2048) || (out_m1_mode != 1 && K >= 4096)) && (K % 32 == 0)) {
                const int g_n = (out_m1_mode == 2 && N == 2048) ? 252 : ((N + 7) / 8);
                k_fp8_m1_v8<ACCUM, OUT_F32><<<g_n, 256, 0, st>>>(W, sc, X, Y, N, K);
                return;
            }
            k_fp8_smallm<1, ACCUM, OUT_F32><<<(N + 7) / 8, 256, 0, st>>>(W, sc, X, Y, N, K);
            return;
        } else {
            k_fp8_m1_splitk<2, ACCUM, OUT_F32, true><<<(N + 3) / 4, 256, 0, st>>>(W, sc, X, Y, N, K);
            return;
        }
    }

    // M = 2..64: Single-kernel Inline BF16->F16 Split-K FP8 Tensor Core MMA (eliminates M=33..64 5x DRAM cliff!)
    if (M >= 2 && M <= 64 && N >= 64 && (K % 64 == 0)) {
        if (K >= 512) {
            dim3 g((N + 15) / 16);
            static const int out_kw = []() {
                const char* e = std::getenv("PICO_OUT_KW");
                return e ? std::atoi(e) : 8; // 8 warps (256t): -0.06ms faster on B=4 & 0-ULP bit-exact with v0.2.1!
            }();
            if (M <= 8 && N <= 2048 && K >= 2048 && out_kw == 2) {
                k_fp8_mma_f16_splitk_inline<1, 2, ACCUM, OUT_F32, SILU_DIV4><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            } else if (M <= 8 && N <= 2048 && K >= 2048 && out_kw == 4) {
                k_fp8_mma_f16_splitk_inline<1, 4, ACCUM, OUT_F32, SILU_DIV4><<<g, 128, 0, st>>>(W, sc, X, Y, M, N, K);
            } else if (M <= 8)  k_fp8_mma_f16_splitk_inline<1, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 16)   k_fp8_mma_f16_splitk_inline<2, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 32)   k_fp8_mma_f16_splitk_inline<4, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            else                k_fp8_mma_f16_splitk_inline<8, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            return;
        }
        if constexpr (!SILU_DIV4) {
            dim3 g((N + 31) / 32);
            if (M <= 8)       k_fp8_mma_f16_inline<1, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 16) k_fp8_mma_f16_inline<2, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 32) k_fp8_mma_f16_inline<4, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            else              k_fp8_mma_f16_inline<8, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            return;
        }
    }

    if constexpr (!SILU_DIV4) {
        dim3 grid((N + 7) / 8);
        if (M == 1)      k_fp8_smallm<1, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, sc, X, Y, N, K);
        else if (M == 2) k_fp8_smallm<2, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, sc, X, Y, N, K);
        else if (M == 4) k_fp8_smallm<4, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, sc, X, Y, N, K);
        else if (M == 8) k_fp8_smallm<8, ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, sc, X, Y, N, K);
        else             k_fp8_smallm_dyn<ACCUM, OUT_F32><<<grid, 256, 0, st>>>(W, sc, X, Y, M, N, K);
    }
}

// ============================================================================
// Native Blackwell 256-Bit (ld_v8_u32) NVFP4 Dense Kernels (DFlash2 + Shadow lm_head)
// Layout: codes [N, K/2] E2M1 + linear UE4M3 scales [N, K/16] + per-row FP32 row_s2 [N]
// ============================================================================
__global__ void k_quant_bf16_to_nvfp4_rowwise(const __nv_bfloat16* __restrict__ src,
                                              uint8_t* __restrict__ dst_codes,
                                              uint8_t* __restrict__ dst_scales,
                                              float* __restrict__ dst_row_s2,
                                              int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* rsrc = src + (size_t)row * K;

    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(rsrc[k])));
    }
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    const float amax   = smem[0];
    const float row_s2 = (amax > 1e-12f) ? (amax / (448.0f * 6.0f)) : 1.0f;
    const float inv_s2 = 1.0f / row_s2;
    if (threadIdx.x == 0) dst_row_s2[row] = row_s2;

    const int n_blk = K >> 4;
    uint2*   c_dst = reinterpret_cast<uint2*>(dst_codes + (size_t)row * (K >> 1));
    uint8_t* s_dst = dst_scales + (size_t)row * n_blk;

    for (int kb = threadIdx.x; kb < n_blk; kb += blockDim.x) {
        const uint4* u = reinterpret_cast<const uint4*>(rsrc + (size_t)kb * 16);
        uint4 u0 = __ldg(u + 0), u1 = __ldg(u + 1);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&u0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&u1);
        float v[16];
        float bmax = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 a = __bfloat1622float2(p0[j]);
            float2 b = __bfloat1622float2(p1[j]);
            v[j * 2 + 0] = a.x; v[j * 2 + 1] = a.y;
            v[8 + j * 2 + 0] = b.x; v[8 + j * 2 + 1] = b.y;
            bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y))));
        }
        const float raw_sc = (bmax > 1e-12f) ? (bmax * inv_s2 / 6.0f) : 0.0f;
        const uint8_t sf_b = f32_to_fp8_e4m3(raw_sc);
        const float q_sc   = fp8_e4m3_to_f32(sf_b);
        const float inv    = (q_sc > 1e-12f) ? (inv_s2 / q_sc) : 0.0f;

        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t lo = f32_to_e2m1_nibble(v[j * 2 + 0] * inv);
            uint8_t hi = f32_to_e2m1_nibble(v[j * 2 + 1] * inv);
            w0 |= (uint32_t)(lo | (hi << 4)) << (j * 8);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t lo = f32_to_e2m1_nibble(v[8 + j * 2 + 0] * inv);
            uint8_t hi = f32_to_e2m1_nibble(v[8 + j * 2 + 1] * inv);
            w1 |= (uint32_t)(lo | (hi << 4)) << (j * 8);
        }
        c_dst[kb] = make_uint2(w0, w1);
        s_dst[kb] = sf_b;
    }
}

__global__ void k_dequant_nvfp4_to_bf16(const uint8_t* __restrict__ codes,
                                        const uint8_t* __restrict__ scales,
                                        const float* __restrict__ row_s2,
                                        __nv_bfloat16* __restrict__ dst,
                                        int N, int K) {
    const int n_blk = K >> 4;
    const size_t total = (size_t)N * n_blk;
    const size_t idx   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int row = (int)(idx / n_blk);
    const int kb  = (int)(idx % n_blk);

    const uint2 cw = __ldg(reinterpret_cast<const uint2*>(codes + (size_t)row * (K >> 1)) + kb);
    const uint32_t sc_h2 = ue4m3_to_f16x2_u32(__ldg(scales + idx));
    const float rs2 = __ldg(row_s2 + row);

    uint32_t h0[4], h1[4];
    e2m1x8_scaled_to_f16x2(cw.x, sc_h2, h0);
    e2m1x8_scaled_to_f16x2(cw.y, sc_h2, h1);

    uint4 o0, o1;
    __nv_bfloat162* p0 = reinterpret_cast<__nv_bfloat162*>(&o0);
    __nv_bfloat162* p1 = reinterpret_cast<__nv_bfloat162*>(&o1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float2 a = __half22float2(*reinterpret_cast<const __half2*>(&h0[j]));
        float2 b = __half22float2(*reinterpret_cast<const __half2*>(&h1[j]));
        p0[j] = __floats2bfloat162_rn(a.x * rs2, a.y * rs2);
        p1[j] = __floats2bfloat162_rn(b.x * rs2, b.y * rs2);
    }
    uint4* dst4 = reinterpret_cast<uint4*>(dst + (size_t)row * K);
    dst4[kb * 2 + 0] = o0;
    dst4[kb * 2 + 1] = o1;
}

template <bool ACCUM, bool OUT_F32>
__global__ void k_nvfp4_m1_v8(const uint8_t* __restrict__ codes,
                              const uint8_t* __restrict__ scales,
                              const float* __restrict__ row_s2,
                              const __nv_bfloat16* __restrict__ X,
                              void* __restrict__ Y_void,
                              int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= N) { pdl_wait(); return; }

    const uint8_t* wc = codes  + (size_t)row * (K >> 1);
    const uint8_t* ws = scales + (size_t)row * (K >> 4);
    const int n_v8    = K >> 6;
    float acc = 0.0f;

    for (int kv = lane; kv < n_v8; kv += 32) {
        uint32_t w[8];
        ld_v8_u32(wc + (size_t)kv * 32, w);
        const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(ws + (size_t)kv * 4));
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc = ue4m3_to_f16x2_u32((s4 >> (sb * 8)) & 0xFFu);
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                uint32_t h[4];
                e2m1x8_scaled_to_f16x2(w[sub], sc, h);
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)kv * 64 + sub * 8));
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                }
            }
        }
    }

    const float s = warp_reduce_sum(acc) * __ldg(row_s2 + row);
    if (lane == 0) {
        if constexpr (OUT_F32) {
            float* Yf = static_cast<float*>(Y_void);
            if constexpr (ACCUM) Yf[row] += s;
            else                 Yf[row] = s;
        } else {
            __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
            float v = s;
            if constexpr (ACCUM) v += bf16_to_f32(Yb[row]);
            Yb[row] = f32_to_bf16(v);
        }
    }
}

template <int M_TILES, int K_WARPS, bool ACCUM, bool OUT_F32>
__global__ void k_nvfp4_mma_f16_splitk_inline(const uint8_t* __restrict__ codes,
                                              const uint8_t* __restrict__ scales,
                                              const float* __restrict__ row_s2,
                                              const __nv_bfloat16* __restrict__ X,
                                              void* __restrict__ Y_void,
                                              int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const uint8_t* c0 = (row0 < N) ? (codes  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1 = (row1 < N) ? (codes  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (scales + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (scales + (size_t)row1 * (K >> 4)) : nullptr;

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    const int n_k256 = K >> 8;
    const bool use_v8 = ((K & 255) == 0) && (n_k256 >= K_WARPS) && ((reinterpret_cast<uintptr_t>(codes) & 31u) == 0u);
    if (use_v8) {
        for (int k256 = wid; k256 < n_k256; k256 += K_WARPS) {
            const int kv = k256 * 4 + tid;
            const int kb = kv * 4;
            const int xo = kv * 8;
            uint32_t w0[8] = {0,0,0,0,0,0,0,0};
            uint32_t w1[8] = {0,0,0,0,0,0,0,0};
            if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
            if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
            const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
            const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
            uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t sc0 = ue4m3_to_f16x2_u32((s0 >> (sb * 8)) & 0xFFu);
                const uint32_t sc1 = ue4m3_to_f16x2_u32((s1 >> (sb * 8)) & 0xFFu);
#pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const int sub = sb * 2 + sub2;
                    e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                    e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                    a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xo + sub)) : z4;
                        mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                        mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                    }
                }
            }
        }
    } else {
        const int n_k64 = K >> 6;
        for (int k64 = wid; k64 < n_k64; k64 += K_WARPS) {
            const int kb = k64 * 4 + tid;
            const int xo = kb * 2;
            const uint2 w0 = c0 ? __ldg(reinterpret_cast<const uint2*>(c0) + kb) : make_uint2(0u, 0u);
            const uint2 w1 = c1 ? __ldg(reinterpret_cast<const uint2*>(c1) + kb) : make_uint2(0u, 0u);
            const uint32_t sc0 = s0p ? ue4m3_to_f16x2_u32(__ldg(s0p + kb)) : 0u;
            const uint32_t sc1 = s1p ? ue4m3_to_f16x2_u32(__ldg(s1p + kb)) : 0u;
            uint32_t b0[4], b1[4], a[4], a2[4];
            e2m1x8_scaled_to_f16x2(w0.x, sc0, b0); e2m1x8_scaled_to_f16x2(w1.x, sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xo + 0)) : z4;
                mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
            }
            e2m1x8_scaled_to_f16x2(w0.y, sc0, b0); e2m1x8_scaled_to_f16x2(w1.y, sc1, b1);
            a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
            a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xo + 1)) : z4;
                mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
            }
        }
    }

    __shared__ float sm_red[K_WARPS][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm_red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        const float sc0 = (row0 < N) ? __ldg(row_s2 + row0) : 0.0f;
        const float sc1 = (row1 < N) ? __ldg(row_s2 + row1) : 0.0f;
        auto store_val = [&](int r, int m, float val) {
            if (r >= N || m >= M) return;
            if constexpr (OUT_F32) {
                float* Yf = static_cast<float*>(Y_void);
                if constexpr (ACCUM) Yf[(size_t)m * N + r] += val;
                else                 Yf[(size_t)m * N + r] = val;
            } else {
                __nv_bfloat16* Yb = static_cast<__nv_bfloat16*>(Y_void);
                if constexpr (ACCUM) val += bf16_to_f32(Yb[(size_t)m * N + r]);
                Yb[(size_t)m * N + r] = f32_to_bf16(val);
            }
        };
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < K_WARPS; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm_red[w][lane][mt * 4 + r];
            }
            store_val(row0, mt * 8 + m0, s[0] * sc0);
            store_val(row0, mt * 8 + m1, s[1] * sc0);
            store_val(row1, mt * 8 + m0, s[2] * sc1);
            store_val(row1, mt * 8 + m1, s[3] * sc1);
        }
    }
}

struct FusedNvfp4ProjDesc {
    const uint8_t* codes[4];
    const uint8_t* scales[4];
    const float*   sc[4];
    __nv_bfloat16* Y[4];
    int            N[4];
    int            cta_end[4];
    int            n_way;
};

__global__ void k_nvfp4_multi_m1(FusedNvfp4ProjDesc desc, const __nv_bfloat16* __restrict__ X, int K) {
    const int bid = blockIdx.x;
    int p = 0;
    if (bid >= desc.cta_end[0]) p = 1;
    if (desc.n_way > 2 && bid >= desc.cta_end[1]) p = 2;
    if (desc.n_way > 3 && bid >= desc.cta_end[2]) p = 3;
    const int base_cta = (p == 0) ? 0 : desc.cta_end[p - 1];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = (bid - base_cta) * 8 + wid;
    const int N    = desc.N[p];
    if (row >= N) { pdl_wait(); return; }

    const uint8_t* wc = desc.codes[p]  + (size_t)row * (K >> 1);
    const uint8_t* ws = desc.scales[p] + (size_t)row * (K >> 4);
    const int n_v8    = K >> 6;
    float acc = 0.0f;
    for (int kv = lane; kv < n_v8; kv += 32) {
        uint32_t w[8];
        ld_v8_u32(wc + (size_t)kv * 32, w);
        const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(ws + (size_t)kv * 4));
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc = ue4m3_to_f16x2_u32((s4 >> (sb * 8)) & 0xFFu);
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                uint32_t h[4];
                e2m1x8_scaled_to_f16x2(w[sub], sc, h);
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)kv * 64 + sub * 8));
                const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
                    float2 xf = __bfloat1622float2(xp[j]);
                    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                }
            }
        }
    }
    const float s = warp_reduce_sum(acc) * __ldg(desc.sc[p] + row);
    if (lane == 0) desc.Y[p][row] = f32_to_bf16(s);
}

template <int M_TILES>
__global__ void k_nvfp4_multi_mma_splitk4(FusedNvfp4ProjDesc desc, const __nv_bfloat16* __restrict__ X, int M, int K) {
    const int bid = blockIdx.x;
    int p = 0;
    if (bid >= desc.cta_end[0]) p = 1;
    if (desc.n_way > 2 && bid >= desc.cta_end[1]) p = 2;
    if (desc.n_way > 3 && bid >= desc.cta_end[2]) p = 3;
    const int base_cta = (p == 0) ? 0 : desc.cta_end[p - 1];

    const int wid  = threadIdx.x >> 5; // 0..3
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = (bid - base_cta) * 16 + gid;
    const int row1 = row0 + 8;
    const int N    = desc.N[p];
    const uint8_t* c0  = (row0 < N) ? (desc.codes[p]  + (size_t)row0 * (K >> 1)) : nullptr;
    const uint8_t* c1  = (row1 < N) ? (desc.codes[p]  + (size_t)row1 * (K >> 1)) : nullptr;
    const uint8_t* s0p = (row0 < N) ? (desc.scales[p] + (size_t)row0 * (K >> 4)) : nullptr;
    const uint8_t* s1p = (row1 < N) ? (desc.scales[p] + (size_t)row1 * (K >> 4)) : nullptr;

    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_k256 = K >> 8;

    for (int k256 = wid; k256 < n_k256; k256 += 4) {
        const int kv = k256 * 4 + tid;
        const int kb = kv * 4;
        const int xo = kv * 8;
        uint32_t w0[8] = {0,0,0,0,0,0,0,0};
        uint32_t w1[8] = {0,0,0,0,0,0,0,0};
        if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
        if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
        const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
        const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
        uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            const uint32_t sc0 = ue4m3_to_f16x2_u32((s0 >> (sb * 8)) & 0xFFu);
            const uint32_t sc1 = ue4m3_to_f16x2_u32((s1 >> (sb * 8)) & 0xFFu);
#pragma unroll
            for (int sub2 = 0; sub2 < 2; ++sub2) {
                const int sub = sb * 2 + sub2;
                e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xo + sub)) : z4;
                    mma_f16_m16n8k16(d[mt], a,  xv.x, xv.y);
                    mma_f16_m16n8k16(d[mt], a2, xv.z, xv.w);
                }
            }
        }
    }

    __shared__ float sm_red[4][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) sm_red[wid][lane][mt * 4 + r] = d[mt][r];
    }
    __syncthreads();

    if (wid == 0) {
        const float sc0 = (row0 < N) ? __ldg(desc.sc[p] + row0) : 0.0f;
        const float sc1 = (row1 < N) ? __ldg(desc.sc[p] + row1) : 0.0f;
        __nv_bfloat16* Yb = desc.Y[p];
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) s[r] += sm_red[w][lane][mt * 4 + r];
            }
            const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
            if (row0 < N) {
                if (gm0 < M) Yb[(size_t)gm0 * N + row0] = f32_to_bf16(s[0] * sc0);
                if (gm1 < M) Yb[(size_t)gm1 * N + row0] = f32_to_bf16(s[1] * sc0);
            }
            if (row1 < N) {
                if (gm0 < M) Yb[(size_t)gm0 * N + row1] = f32_to_bf16(s[2] * sc1);
                if (gm1 < M) Yb[(size_t)gm1 * N + row1] = f32_to_bf16(s[3] * sc1);
            }
        }
    }
}

__global__ void k_nvfp4_m1_silu_gate_up(const uint8_t* __restrict__ Wg_c,
                                        const uint8_t* __restrict__ Wg_s,
                                        const float* __restrict__ scg,
                                        const uint8_t* __restrict__ Wu_c,
                                        const uint8_t* __restrict__ Wu_s,
                                        const float* __restrict__ scu,
                                        const __nv_bfloat16* __restrict__ X,
                                        __nv_bfloat16* __restrict__ Y,
                                        int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= N) { pdl_wait(); return; }

    const int n_v8 = K >> 6;
    auto run_dot = [&](const uint8_t* wc, const uint8_t* ws) -> float {
        float acc = 0.0f;
        for (int kv = lane; kv < n_v8; kv += 32) {
            uint32_t w[8];
            ld_v8_u32(wc + (size_t)kv * 32, w);
            const uint32_t s4 = __ldg(reinterpret_cast<const uint32_t*>(ws + (size_t)kv * 4));
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t sc = ue4m3_to_f16x2_u32((s4 >> (sb * 8)) & 0xFFu);
#pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const int sub = sb * 2 + sub2;
                    uint32_t h[4];
                    e2m1x8_scaled_to_f16x2(w[sub], sc, h);
                    uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + (size_t)kv * 64 + sub * 8));
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 wf = __half22float2(*reinterpret_cast<const __half2*>(&h[j]));
                        float2 xf = __bfloat1622float2(xp[j]);
                        acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                    }
                }
            }
        }
        return warp_reduce_sum(acc);
    };
    const float ag = run_dot(Wg_c + (size_t)row * (K >> 1), Wg_s + (size_t)row * (K >> 4)) * __ldg(scg + row);
    const float au = run_dot(Wu_c + (size_t)row * (K >> 1), Wu_s + (size_t)row * (K >> 4)) * __ldg(scu + row);
    if (lane == 0) Y[row] = f32_to_bf16(silu_f32(ag) * au);
}

template <int M_TILES, int K_WARPS>
__global__ void k_nvfp4_mma_f16_splitk_silu_gate_up(const uint8_t* __restrict__ Wg_c,
                                                    const uint8_t* __restrict__ Wg_s,
                                                    const float* __restrict__ scg,
                                                    const uint8_t* __restrict__ Wu_c,
                                                    const uint8_t* __restrict__ Wu_s,
                                                    const float* __restrict__ scu,
                                                    const __nv_bfloat16* __restrict__ X,
                                                    __nv_bfloat16* __restrict__ Y,
                                                    int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const uint4* xm[M_TILES];
    float dg[M_TILES][4], du[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        dg[mt][0]=0.0f; dg[mt][1]=0.0f; dg[mt][2]=0.0f; dg[mt][3]=0.0f;
        du[mt][0]=0.0f; du[mt][1]=0.0f; du[mt][2]=0.0f; du[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    const int n_k256 = K >> 8;

    auto run_mat = [&](const uint8_t* Wc, const uint8_t* Ws, float (&acc)[M_TILES][4]) {
        const uint8_t* c0  = (row0 < N) ? (Wc + (size_t)row0 * (K >> 1)) : nullptr;
        const uint8_t* c1  = (row1 < N) ? (Wc + (size_t)row1 * (K >> 1)) : nullptr;
        const uint8_t* s0p = (row0 < N) ? (Ws + (size_t)row0 * (K >> 4)) : nullptr;
        const uint8_t* s1p = (row1 < N) ? (Ws + (size_t)row1 * (K >> 4)) : nullptr;
        for (int k256 = wid; k256 < n_k256; k256 += K_WARPS) {
            const int kv = k256 * 4 + tid;
            const int kb = kv * 4;
            const int xo = kv * 8;
            uint32_t w0[8] = {0,0,0,0,0,0,0,0};
            uint32_t w1[8] = {0,0,0,0,0,0,0,0};
            if (c0) ld_v8_u32(c0 + (size_t)kv * 32, w0);
            if (c1) ld_v8_u32(c1 + (size_t)kv * 32, w1);
            const uint32_t s0 = s0p ? __ldg(reinterpret_cast<const uint32_t*>(s0p + kb)) : 0u;
            const uint32_t s1 = s1p ? __ldg(reinterpret_cast<const uint32_t*>(s1p + kb)) : 0u;
            uint32_t b0[4], b1[4], a[4], a2[4];
#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint32_t sc0 = ue4m3_to_f16x2_u32((s0 >> (sb * 8)) & 0xFFu);
                const uint32_t sc1 = ue4m3_to_f16x2_u32((s1 >> (sb * 8)) & 0xFFu);
#pragma unroll
                for (int sub2 = 0; sub2 < 2; ++sub2) {
                    const int sub = sb * 2 + sub2;
                    e2m1x8_scaled_to_f16x2(w0[sub], sc0, b0);
                    e2m1x8_scaled_to_f16x2(w1[sub], sc1, b1);
                    a[0]=b0[0]; a[1]=b1[0]; a[2]=b0[1]; a[3]=b1[1];
                    a2[0]=b0[2]; a2[1]=b1[2]; a2[2]=b0[3]; a2[3]=b1[3];
#pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        uint4 xv = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xo + sub)) : z4;
                        mma_f16_m16n8k16(acc[mt], a,  xv.x, xv.y);
                        mma_f16_m16n8k16(acc[mt], a2, xv.z, xv.w);
                    }
                }
            }
        }
    };
    run_mat(Wg_c, Wg_s, dg);
    run_mat(Wu_c, Wu_s, du);

    constexpr int kSmMT = (M_TILES > 2) ? 2 : M_TILES;
    __shared__ float sm_g[K_WARPS][32][kSmMT * 4];
    __shared__ float sm_u[K_WARPS][32][kSmMT * 4];
    const float sg0 = (wid == 0 && row0 < N) ? __ldg(scg + row0) : 0.0f;
    const float sg1 = (wid == 0 && row1 < N) ? __ldg(scg + row1) : 0.0f;
    const float su0 = (wid == 0 && row0 < N) ? __ldg(scu + row0) : 0.0f;
    const float su1 = (wid == 0 && row1 < N) ? __ldg(scu + row1) : 0.0f;
    const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
    for (int mt0 = 0; mt0 < M_TILES; mt0 += kSmMT) {
        if constexpr (M_TILES > kSmMT) {
            if (mt0 > 0) __syncthreads();
        }
#pragma unroll
        for (int lm = 0; lm < kSmMT; ++lm) {
            const int mt = mt0 + lm;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sm_g[wid][lane][lm * 4 + r] = dg[mt][r];
                sm_u[wid][lane][lm * 4 + r] = du[mt][r];
            }
        }
        __syncthreads();

        if (wid == 0) {
#pragma unroll
            for (int lm = 0; lm < kSmMT; ++lm) {
                const int mt = mt0 + lm;
                float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
#pragma unroll
                for (int w = 0; w < K_WARPS; ++w) {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        ag[r] += sm_g[w][lane][lm * 4 + r];
                        au[r] += sm_u[w][lane][lm * 4 + r];
                    }
                }
                const int gm0 = mt * 8 + m0, gm1 = mt * 8 + m1;
                if (row0 < N) {
                    if (gm0 < M) Y[(size_t)gm0 * N + row0] = f32_to_bf16(silu_f32(ag[0] * sg0) * (au[0] * su0));
                    if (gm1 < M) Y[(size_t)gm1 * N + row0] = f32_to_bf16(silu_f32(ag[1] * sg0) * (au[1] * su0));
                }
                if (row1 < N) {
                    if (gm0 < M) Y[(size_t)gm0 * N + row1] = f32_to_bf16(silu_f32(ag[2] * sg1) * (au[2] * su1));
                    if (gm1 < M) Y[(size_t)gm1 * N + row1] = f32_to_bf16(silu_f32(ag[3] * sg1) * (au[3] * su1));
                }
            }
        }
    }
}

template <bool ACCUM, bool OUT_F32>
void dispatch_nvfp4_smallm(const DenseMat& W, const __nv_bfloat16* X, void* Y, int M, cudaStream_t st) {
    if (M == 1 && (W.K % 64 == 0)) {
        k_nvfp4_m1_v8<ACCUM, OUT_F32><<<(W.N + 7) / 8, 256, 0, st>>>(
            W.nvfp4_codes, W.nvfp4_scales, W.row_scale, X, Y, W.N, W.K);
        return;
    }
    dim3 g((W.N + 15) / 16);
    if (M <= 8)       k_nvfp4_mma_f16_splitk_inline<1, 4, ACCUM, OUT_F32><<<g, 128, 0, st>>>(W.nvfp4_codes, W.nvfp4_scales, W.row_scale, X, Y, M, W.N, W.K);
    else if (M <= 16) k_nvfp4_mma_f16_splitk_inline<2, 4, ACCUM, OUT_F32><<<g, 128, 0, st>>>(W.nvfp4_codes, W.nvfp4_scales, W.row_scale, X, Y, M, W.N, W.K);
    else if (M <= 32) k_nvfp4_mma_f16_splitk_inline<4, 4, ACCUM, OUT_F32><<<g, 128, 0, st>>>(W.nvfp4_codes, W.nvfp4_scales, W.row_scale, X, Y, M, W.N, W.K);
    else              k_nvfp4_mma_f16_splitk_inline<8, 4, ACCUM, OUT_F32><<<g, 128, 0, st>>>(W.nvfp4_codes, W.nvfp4_scales, W.row_scale, X, Y, M, W.N, W.K);
}

// ============================================================================
// Vectorized float4 Argmax, Exact Radix Top-K (K <= 256), and GPU Speculative
// Stochastic Rejection Sampling (0 host logits D2H! 100% static CUDA Graph safe!)
// ============================================================================
__global__ void k_argmax_rows_f32(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int V) {
    const int row = blockIdx.x;
    const float* x = logits + (size_t)row * V;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    auto consider = [&](float v, int32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    };
    const int n4 = V >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x);
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        float4 f = __ldg(x4 + i);
        int base = i << 2;
        consider(f.x, base + 0);
        consider(f.y, base + 1);
        consider(f.z, base + 2);
        consider(f.w, base + 3);
    }
    const int tail_i = (n4 << 2) + threadIdx.x;
    if (tail_i < V) consider(__ldg(x + tail_i), tail_i);

    // Warp reduce
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[32];
    __shared__ int32_t si[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        int nw = blockDim.x >> 5;
        best_v = (lane < nw) ? sv[lane] : -FLT_MAX;
        best_i = (lane < nw) ? si[lane] : 0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[row] = best_i;
    }
}

__device__ __forceinline__ uint32_t f32_to_ord_u32(float f) {
    if (isnan(f)) f = -FLT_MAX;
    if (f == 0.0f) f = 0.0f; // canonicalize -0.0f -> +0.0f
    uint32_t bits = __float_as_uint(f);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ float ord_u32_to_f32(uint32_t o) {
    uint32_t bits = (o & 0x80000000u) ? (o ^ 0x80000000u) : ~o;
    return __uint_as_float(bits);
}

// 256-bin descending suffix-sum cut finder (tx < 256 participates; safe inside 256 or 512 thread CTA!)
__device__ __forceinline__ void sample_radix256_find_cut(const int32_t* sm_hist,
                                                         int target_k,
                                                         int32_t& sm_cut,
                                                         int32_t& sm_gt) {
    __shared__ int32_t sm_wsum[8];
    const int tx = threadIdx.x;
    int bin = 0, c = 0, v = 0, wid = 0, lane = 0;
    if (tx < 256) {
        wid  = tx >> 5;
        lane = tx & 31;
        bin  = 255 - tx;
        c    = sm_hist[bin];
        v    = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, v, off);
            if (lane >= off) v += n;
        }
        if (lane == 31) sm_wsum[wid] = v;
    }
    __syncthreads();
    if (tx < 32) {
        int ws = (tx < 8) ? sm_wsum[tx] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, ws, off);
            if (tx >= off) ws += n;
        }
        if (tx < 8) sm_wsum[tx] = ws;
    }
    __syncthreads();
    if (tx < 256) {
        int pref = (wid > 0) ? sm_wsum[wid - 1] : 0;
        int incl = pref + v;
        int excl = incl - c;
        if (excl < target_k && incl >= target_k) {
            sm_cut = bin;
            sm_gt  = excl;
        } else if (tx == 255 && incl < target_k) {
            sm_cut = 0;
            sm_gt  = incl;
        }
    }
    __syncthreads();
}

// Deterministic smallest-index emission for 4 contiguous elements per thread across 512 threads!
// Guarantees strictly ascending global index order (0, 1, 2, 3, 4, ...) with only 1 scan per 2048 elems.
__device__ __forceinline__ void det_emit_ord4_512(uint32_t* sm_ord_out,
                                                  int32_t* sm_id_out,
                                                  int32_t& sm_cnt,
                                                  int32_t* sm_wcnt,
                                                  int32_t* sm_woff,
                                                  uint32_t eq_ord,
                                                  int32_t base_id,
                                                  uint32_t take_mask4,
                                                  int K_limit) {
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5; // 0..15
    const int lane = tx & 31;
    const int c_loc = __popc(take_mask4);
    int w_scan = c_loc;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int n = __shfl_up_sync(0xFFFFFFFFu, w_scan, off);
        if (lane >= off) w_scan += n;
    }
    const int rank = w_scan - c_loc;
    if (lane == 31) sm_wcnt[wid] = w_scan;
    __syncthreads();
    if (wid == 0) {
        int c = (lane < 16) ? sm_wcnt[lane] : 0;
        int s = c;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            int n = __shfl_up_sync(0xFFFFFFFFu, s, off);
            if (lane >= off) s += n;
        }
        if (lane < 16) sm_woff[lane] = s - c;
        if (lane == 15) sm_wcnt[16] = s;
    }
    __syncthreads();
    const int tot = sm_wcnt[16];
    if (tot > 0) {
        const int base = sm_cnt;
        if (take_mask4) {
            int dst = base + sm_woff[wid] + rank;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if ((take_mask4 & (1u << u)) && dst < K_limit) {
                    sm_ord_out[dst] = eq_ord;
                    sm_id_out[dst]  = base_id + u;
                    ++dst;
                }
            }
        }
        __syncthreads();
        if (tx == 0) sm_cnt = min(K_limit, base + tot);
        __syncthreads();
    }
}

// Stage 1 Exact Radix Top-K (1 <= K <= 256): ONE SINGLE coalesced float4 DRAM pass per row!
// Grid = (n_splits, M) where n_splits = (V + 8191) / 8192 (31 for V=248320).
// Block = 512 -> each thread holds 4 float4 (16 floats) in 16 pure registers (0 spills, ~250 GB/s!).
__global__ void k_topk_radix_stage1(const float* __restrict__ logits,
                                    uint32_t* __restrict__ part_ord, // [M, n_splits, kMaxSampleTopK]
                                    int32_t* __restrict__ part_id,   // [M, n_splits, kMaxSampleTopK]
                                    int V,
                                    int K_arg,
                                    const BatchStepMeta* __restrict__ d_meta) {
    const int row    = blockIdx.y;
    const int sp     = blockIdx.x;
    const int tx     = threadIdx.x; // 0..511
    const int start  = sp * 8192;
    const int end    = min(V, start + 8192);
    const int K_raw  = d_meta ? d_meta->max_top_k : K_arg;
    const int K      = max(1, min(kMaxSampleTopK, K_raw));
    const int n_elem = max(0, end - start);
    const int K_take = min(K, n_elem);

    const float* x = logits + (size_t)row * V;
    uint32_t ord[16];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int base = start + (j * 512 + tx) * 4;
        if (base + 3 < end) {
            float4 f = __ldg(reinterpret_cast<const float4*>(x + base));
            ord[j * 4 + 0] = f32_to_ord_u32(f.x);
            ord[j * 4 + 1] = f32_to_ord_u32(f.y);
            ord[j * 4 + 2] = f32_to_ord_u32(f.z);
            ord[j * 4 + 3] = f32_to_ord_u32(f.w);
        } else {
            ord[j * 4 + 0] = (base + 0 < end) ? f32_to_ord_u32(__ldg(x + base + 0)) : 0u;
            ord[j * 4 + 1] = (base + 1 < end) ? f32_to_ord_u32(__ldg(x + base + 1)) : 0u;
            ord[j * 4 + 2] = (base + 2 < end) ? f32_to_ord_u32(__ldg(x + base + 2)) : 0u;
            ord[j * 4 + 3] = (base + 3 < end) ? f32_to_ord_u32(__ldg(x + base + 3)) : 0u;
        }
    }

    __shared__ int32_t  sm_hist[256];
    __shared__ uint32_t sm_out_ord[kMaxSampleTopK];
    __shared__ int32_t  sm_out_id[kMaxSampleTopK];
    __shared__ int32_t  sm_cut, sm_gt, sm_out_cnt;
    __shared__ int32_t  sm_wcnt[17], sm_woff[16];

    if (tx == 0) sm_out_cnt = 0;
    __syncthreads();

    uint32_t prefix_mask = 0u;
    uint32_t prefix_val  = 0u;
    int need = K_take;

    for (int shift = 24; shift >= 0 && need > 0; shift -= 8) {
        if (tx < 256) sm_hist[tx] = 0;
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 16; ++e) {
            const int idx = start + ((e >> 2) * 512 + tx) * 4 + (e & 3);
            if (idx < end && (ord[e] & prefix_mask) == prefix_val) {
                atomicAdd(&sm_hist[(ord[e] >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        sample_radix256_find_cut(sm_hist, need, sm_cut, sm_gt);
        const uint32_t cut_b = (uint32_t)sm_cut;
        const int gt = sm_gt;
        if (gt > 0) {
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                const int idx = start + ((e >> 2) * 512 + tx) * 4 + (e & 3);
                if (idx < end && (ord[e] & prefix_mask) == prefix_val &&
                    (((ord[e] >> shift) & 255u) > cut_b)) {
                    int pos = atomicAdd(&sm_out_cnt, 1);
                    if (pos < K_take) {
                        sm_out_ord[pos] = ord[e];
                        sm_out_id[pos]  = idx;
                    }
                }
            }
            __syncthreads();
        }
        need -= gt;
        prefix_mask |= (0xFFu << shift);
        prefix_val  |= (cut_b << shift);
    }

    // Exact FP32 ties at ord == prefix_val: emit strictly smallest indices deterministically!
    if (need > 0 && sm_out_cnt < K_take) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (sm_out_cnt >= K_take) break;
            const int base = start + (j * 512 + tx) * 4;
            uint32_t mask4 = 0u;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if ((base + u < end) && (ord[j * 4 + u] == prefix_val)) mask4 |= (1u << u);
            }
            det_emit_ord4_512(sm_out_ord, sm_out_id, sm_out_cnt, sm_wcnt, sm_woff,
                              prefix_val, base, mask4, K_take);
        }
    }

    const size_t out_off = ((size_t)row * gridDim.x + sp) * kMaxSampleTopK;
    if (tx < K) {
        part_ord[out_off + tx] = (tx < K_take) ? sm_out_ord[tx] : 0u;
        part_id[out_off + tx]  = (tx < K_take) ? sm_out_id[tx]  : 0x7fffffff;
    }
}

// Stage 2 Exact Radix Top-K Merge + 256-Element Descending Bitonic Sort (1 CTA / row, Block = 256!)
// Output stride is always kMaxSampleTopK (256) so static CUDA Graphs need zero dynamic pointer math!
__global__ void k_topk_radix_stage2(const uint32_t* __restrict__ part_ord, // [M, n_splits, 256]
                                    const int32_t* __restrict__ part_id,   // [M, n_splits, 256]
                                    int32_t* __restrict__ out_ids,         // [M, out_stride]
                                    float* __restrict__ out_vals,          // [M, out_stride]
                                    int n_splits,
                                    int K_arg,
                                    int out_stride,
                                    const BatchStepMeta* __restrict__ d_meta) {
    const int row   = blockIdx.x;
    const int tx    = threadIdx.x; // 0..255
    const int K_raw = d_meta ? d_meta->max_top_k : K_arg;
    const int K     = max(1, min(kMaxSampleTopK, K_raw));
    const int total = n_splits * K;

    const uint32_t* row_ord = part_ord + (size_t)row * n_splits * kMaxSampleTopK;
    const int32_t*  row_id  = part_id  + (size_t)row * n_splits * kMaxSampleTopK;

    __shared__ int32_t  sm_hist[256];
    __shared__ uint32_t sm_out_ord[kMaxSampleTopK];
    __shared__ int32_t  sm_out_id[kMaxSampleTopK];
    __shared__ int32_t  sm_cut, sm_gt, sm_out_cnt;

    if (tx == 0) sm_out_cnt = 0;
    sm_out_ord[tx] = 0u;
    sm_out_id[tx]  = 0x7fffffff;
    __syncthreads();

    auto load_pair = [&](int p, uint32_t& o, int32_t& id) {
        const int sp = p / K;
        const int k  = p % K;
        const size_t off = (size_t)sp * kMaxSampleTopK + k;
        o  = __ldg(row_ord + off);
        id = __ldg(row_id  + off);
    };

    uint32_t prefix_mask = 0u;
    uint32_t prefix_val  = 0u;
    int need = K;

    for (int shift = 24; shift >= 0 && need > 0; shift -= 8) {
        sm_hist[tx] = 0;
        __syncthreads();
        for (int p = tx; p < total; p += 256) {
            uint32_t o; int32_t id;
            load_pair(p, o, id);
            if (id != 0x7fffffff && (o & prefix_mask) == prefix_val) {
                atomicAdd(&sm_hist[(o >> shift) & 255u], 1);
            }
        }
        __syncthreads();
        sample_radix256_find_cut(sm_hist, need, sm_cut, sm_gt);
        const uint32_t cut_b = (uint32_t)sm_cut;
        const int gt = sm_gt;
        if (gt > 0) {
            for (int p = tx; p < total; p += 256) {
                uint32_t o; int32_t id;
                load_pair(p, o, id);
                if (id != 0x7fffffff && (o & prefix_mask) == prefix_val &&
                    (((o >> shift) & 255u) > cut_b)) {
                    int pos = atomicAdd(&sm_out_cnt, 1);
                    if (pos < K) {
                        sm_out_ord[pos] = o;
                        sm_out_id[pos]  = id;
                    }
                }
            }
            __syncthreads();
        }
        need -= gt;
        prefix_mask |= (0xFFu << shift);
        prefix_val  |= (cut_b << shift);
    }

    // Exact FP32 tie-breaking across splits by smallest id (radix on inv_id = 0xFFFFFF - id)!
    if (need > 0 && sm_out_cnt < K) {
        uint32_t id_mask = 0u;
        uint32_t id_val  = 0u;
        for (int shift = 16; shift >= 0 && need > 0; shift -= 8) {
            sm_hist[tx] = 0;
            __syncthreads();
            for (int p = tx; p < total; p += 256) {
                uint32_t o; int32_t id;
                load_pair(p, o, id);
                if (id != 0x7fffffff && o == prefix_val) {
                    uint32_t inv_id = 0xFFFFFFu - (uint32_t)id;
                    if ((inv_id & id_mask) == id_val) {
                        atomicAdd(&sm_hist[(inv_id >> shift) & 255u], 1);
                    }
                }
            }
            __syncthreads();
            sample_radix256_find_cut(sm_hist, need, sm_cut, sm_gt);
            const uint32_t cut_b = (uint32_t)sm_cut;
            const int gt = sm_gt;
            if (gt > 0) {
                for (int p = tx; p < total; p += 256) {
                    uint32_t o; int32_t id;
                    load_pair(p, o, id);
                    if (id != 0x7fffffff && o == prefix_val) {
                        uint32_t inv_id = 0xFFFFFFu - (uint32_t)id;
                        if ((inv_id & id_mask) == id_val && (((inv_id >> shift) & 255u) > cut_b)) {
                            int pos = atomicAdd(&sm_out_cnt, 1);
                            if (pos < K) { sm_out_ord[pos] = o; sm_out_id[pos] = id; }
                        }
                    }
                }
                __syncthreads();
            }
            need -= gt;
            id_mask |= (0xFFu << shift);
            id_val  |= (cut_b << shift);
        }
        if (need > 0 && sm_out_cnt < K) {
            for (int p = tx; p < total; p += 256) {
                uint32_t o; int32_t id;
                load_pair(p, o, id);
                if (id != 0x7fffffff && o == prefix_val && ((0xFFFFFFu - (uint32_t)id) == id_val)) {
                    int pos = atomicAdd(&sm_out_cnt, 1);
                    if (pos < K) { sm_out_ord[pos] = o; sm_out_id[pos] = id; }
                }
            }
            __syncthreads();
        }
    }

    // 256-element descending bitonic sort on (sm_out_ord, sm_out_id): higher ord first, lower id on ties!
    for (int k = 2; k <= kMaxSampleTopK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tx ^ j;
            if (ixj > tx) {
                const uint32_t oa = sm_out_ord[tx],  ob = sm_out_ord[ixj];
                const int32_t  ia = sm_out_id[tx],   ib = sm_out_id[ixj];
                const bool a_better = (oa > ob) || (oa == ob && ia < ib);
                const bool desc_dir = ((tx & k) == 0); // true -> put better element at tx
                if (a_better != desc_dir) {
                    sm_out_ord[tx]  = ob; sm_out_id[tx]  = ib;
                    sm_out_ord[ixj] = oa; sm_out_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tx < K) {
        out_ids[(size_t)row * out_stride + tx]  = sm_out_id[tx];
        out_vals[(size_t)row * out_stride + tx] = ord_u32_to_f32(sm_out_ord[tx]);
    }
}

// Helper: build exact temperature + top_k + top_p filtered distribution in SMEM (matching CPU build_filtered_probs!)
// Runs on Thread 0 of a CTA (<= 256 elems -> < 2 us, FP64 sums for 100% exact CPU parity!).
__device__ __forceinline__ int device_build_filtered_probs(const int32_t* row_ids,
                                                           const float* row_vals,
                                                           int k_eff,
                                                           float temperature,
                                                           float top_p,
                                                           int32_t* sm_ids,
                                                           float* sm_probs) {
    const float max_l = row_vals[0];
    const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
    double sum = 0.0;
    for (int i = 0; i < k_eff; ++i) {
        sm_ids[i] = row_ids[i];
        double p = exp((double)(row_vals[i] - max_l) * (double)inv_t);
        sm_probs[i] = (float)p;
        sum += p;
    }
    const double inv_sum = (sum > 0.0) ? (1.0 / sum) : 0.0;
    for (int i = 0; i < k_eff; ++i) {
        sm_probs[i] = (float)((double)sm_probs[i] * inv_sum);
    }
    int keep = k_eff;
    if (top_p > 0.0f && top_p < 1.0f) {
        double cdf = 0.0;
        keep = 0;
        for (int i = 0; i < k_eff; ++i) {
            cdf += (double)sm_probs[i];
            keep = i + 1;
            if (cdf >= (double)top_p) break;
        }
        double renorm = 0.0;
        for (int i = 0; i < keep; ++i) renorm += (double)sm_probs[i];
        const double inv_r = (renorm > 0.0) ? (1.0 / renorm) : 0.0;
        for (int i = 0; i < keep; ++i) sm_probs[i] = (float)((double)sm_probs[i] * inv_r);
    }
    return keep;
}

__device__ __forceinline__ int32_t device_sample_from_probs(const int32_t* ids,
                                                            const float* probs,
                                                            int n,
                                                            float u) {
    float cdf = 0.0f;
    for (int i = 0; i < n; ++i) {
        cdf += probs[i];
        if (u < cdf) return ids[i];
    }
    return ids[n - 1];
}

// GPU Speculative Rejection Verification + Residual Resampling for B slots in 1 single launch (Grid = B, Block = 32)!
// Handles MIXED greedy + stochastic slots in the same batch with ZERO host logits transfer!
__global__ void k_spec_verify_sample_batch(const int32_t* __restrict__ topk_ids,  // [B * blk, 256]
                                           const float* __restrict__ topk_vals,   // [B * blk, 256]
                                           const int32_t* __restrict__ verify_ids,// [B * blk]
                                           const BatchStepMeta* __restrict__ meta,
                                           VerifyResult* __restrict__ out_res,    // [B]
                                           int blk) {
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    const int n_drafts = blk - 1;
    const int row_base = b * blk;

    if (meta->greedy[b] || meta->temperature[b] <= 0.0f) {
        int n_acc = 0;
        for (int k = 0; k < n_drafts; ++k) {
            const int32_t target_top1 = topk_ids[(size_t)(row_base + k) * kMaxSampleTopK + 0];
            const int32_t dtok = verify_ids[row_base + 1 + k];
            if (target_top1 == dtok) ++n_acc;
            else break;
        }
        out_res[b].n_accept  = n_acc;
        out_res[b].bonus_tok = topk_ids[(size_t)(row_base + n_acc) * kMaxSampleTopK + 0];
        return;
    }

    const float temp  = meta->temperature[b];
    const float top_p = meta->top_p[b];
    const int k_req   = (meta->top_k[b] > 0 && meta->top_k[b] <= kMaxSampleTopK) ? meta->top_k[b] : kMaxSampleTopK;
    const int k_eff   = max(1, min(k_req, meta->max_top_k));
    const int32_t* slot_cand  = meta->slot_cand[b];
    const float*   slot_qrows = meta->slot_qrows[b];

    __shared__ int32_t sm_ids[kMaxSampleTopK];
    __shared__ float   sm_p[kMaxSampleTopK];
    __shared__ float   sm_r[kMaxSampleTopK];

    int n_acc = 0;
    bool rejected = false;
    int32_t bonus_tok = 0;

    for (int k = 0; k < n_drafts; ++k) {
        const size_t roff = (size_t)(row_base + k) * kMaxSampleTopK;
        const int keep = device_build_filtered_probs(
            topk_ids + roff, topk_vals + roff, k_eff, temp, top_p, sm_ids, sm_p);
        const int32_t dtok = verify_ids[row_base + 1 + k];

        float p_tok = 0.0f;
        for (int i = 0; i < keep; ++i) {
            if (sm_ids[i] == dtok) { p_tok = sm_p[i]; break; }
        }
        float q_tok = 0.0f;
        const int32_t* cand_k  = slot_cand  + k * kDfSelTopK;
        const float*   qrows_k = slot_qrows + k * kDfSelTopK;
        for (int c = 0; c < kDfSelTopK; ++c) {
            if (cand_k[c] == dtok) { q_tok = qrows_k[c]; break; }
        }
        const float accept_prob = (q_tok > 0.0f) ? fminf(1.0f, p_tok / q_tok) : 0.0f;
        if (meta->u_acc[b][k] < accept_prob) {
            ++n_acc;
        } else {
            double rsum = 0.0;
            for (int i = 0; i < keep; ++i) {
                float qc = 0.0f;
                const int32_t cid = sm_ids[i];
                for (int c = 0; c < kDfSelTopK; ++c) {
                    if (cand_k[c] == cid) { qc = qrows_k[c]; break; }
                }
                const float rv = fmaxf(0.0f, sm_p[i] - qc);
                sm_r[i] = rv;
                rsum += (double)rv;
            }
            if (rsum > 1e-12) {
                const double inv_r = 1.0 / rsum;
                for (int i = 0; i < keep; ++i) sm_r[i] = (float)((double)sm_r[i] * inv_r);
                bonus_tok = device_sample_from_probs(sm_ids, sm_r, keep, meta->u_res[b][k]);
            } else {
                bonus_tok = device_sample_from_probs(sm_ids, sm_p, keep, meta->u_res[b][k]);
            }
            rejected = true;
            break;
        }
    }

    if (!rejected) {
        const size_t roff = (size_t)(row_base + n_drafts) * kMaxSampleTopK;
        const int keep = device_build_filtered_probs(
            topk_ids + roff, topk_vals + roff, k_eff, temp, top_p, sm_ids, sm_p);
        bonus_tok = device_sample_from_probs(sm_ids, sm_p, keep, meta->u_res[b][n_drafts]);
    }

    out_res[b].n_accept  = n_acc;
    out_res[b].bonus_tok = bonus_tok;
}

// GPU single-row sampling (blk == 1 decode or prefill first token) for B slots (Grid = B, Block = 32)!
__global__ void k_sample_rows_batch(const int32_t* __restrict__ topk_ids, // [B, 256]
                                    const float* __restrict__ topk_vals,  // [B, 256]
                                    const BatchStepMeta* __restrict__ meta,
                                    int32_t* __restrict__ out_ids) {      // [B]
    if (threadIdx.x != 0) return;
    const int b = blockIdx.x;
    const size_t roff = (size_t)b * kMaxSampleTopK;
    if (meta->greedy[b] || meta->temperature[b] <= 0.0f) {
        out_ids[b] = topk_ids[roff + 0];
        return;
    }
    const int k_req = (meta->top_k[b] > 0 && meta->top_k[b] <= kMaxSampleTopK) ? meta->top_k[b] : kMaxSampleTopK;
    const int k_eff = max(1, min(k_req, meta->max_top_k));
    __shared__ int32_t sm_ids[kMaxSampleTopK];
    __shared__ float   sm_p[kMaxSampleTopK];
    const int keep = device_build_filtered_probs(
        topk_ids + roff, topk_vals + roff, k_eff, meta->temperature[b], meta->top_p[b], sm_ids, sm_p);
    out_ids[b] = device_sample_from_probs(sm_ids, sm_p, keep, meta->u_res[b][0]);
}

// GPU tree-row sampling (DDTree verify: B * N rows -> out_ids[B * N], 100% mathematically lossless!)
__global__ void k_sample_tree_rows_batch(const int32_t* __restrict__ topk_ids, // [B * N, 256]
                                         const float* __restrict__ topk_vals,  // [B * N, 256]
                                         const BatchStepMeta* __restrict__ meta,
                                         int32_t* __restrict__ out_ids,        // [B * N]
                                         int N) {
    if (threadIdx.x != 0) return;
    const int row = blockIdx.x;
    const int b   = row / N;
    const int n   = row % N;
    const size_t roff = (size_t)row * kMaxSampleTopK;
    if (meta->greedy[b] || meta->temperature[b] <= 0.0f) {
        out_ids[row] = topk_ids[roff + 0];
        return;
    }
    const int k_req = (meta->top_k[b] > 0 && meta->top_k[b] <= kMaxSampleTopK) ? meta->top_k[b] : kMaxSampleTopK;
    const int k_eff = max(1, min(k_req, meta->max_top_k));
    __shared__ int32_t sm_ids[kMaxSampleTopK];
    __shared__ float   sm_p[kMaxSampleTopK];
    const int keep = device_build_filtered_probs(
        topk_ids + roff, topk_vals + roff, k_eff, meta->temperature[b], meta->top_p[b], sm_ids, sm_p);
    out_ids[row] = device_sample_from_probs(sm_ids, sm_p, keep, meta->u_res[b][n]);
}

// Two-stage exact global Top-K (K <= 16) over [M, V]
constexpr int kTopKBlocks     = 64;
constexpr int kFastTopKBlocks = 128;

__device__ __forceinline__ void warp_bitonic_desc32(float& v) {
    const int lane = threadIdx.x;
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, v, j);
            bool asc = ((lane & k) != 0);
            bool lo  = ((lane & j) == 0);
            bool take_max = (asc == !lo);
            v = take_max ? fmaxf(v, ov) : fminf(v, ov);
        }
    }
}

// ZERO-BARRIER 1-Warp-CTA Threshold-Filter Exact Top-K (K <= 16) for V >= 2048!
// Grid = (128, M), Block = 32 (39 regs, 0 barriers, 0 stack frame -> 3.2x faster: 0.180 -> 0.056 ms!)
// 100% mathematically exact on ALL inputs including arbitrary ties & adversarial distributions!
__global__ void k_topk_stage1_fast(const float* __restrict__ logits,
                                   float* __restrict__ part_v,
                                   int32_t* __restrict__ part_i,
                                   int V, int K) {
    const int row   = blockIdx.y;
    const int bid   = blockIdx.x;
    const int lane  = threadIdx.x; // 0..31
    const int chunk = (((V + kFastTopKBlocks - 1) / kFastTopKBlocks) + 3) & ~3;
    const int start = bid * chunk;
    const int end   = min(V, start + chunk);
    const float* x  = logits + (size_t)row * V;
    float* pv       = part_v + ((size_t)row * kFastTopKBlocks + bid) * K;
    int32_t* pi     = part_i + ((size_t)row * kFastTopKBlocks + bid) * K;

    if (start >= end) {
        if (lane < K) { pv[lane] = -FLT_MAX; pi[lane] = 0x7fffffff; }
        return;
    }

    // Pass 1: coalesced float4 scan -> per-lane max
    float lmax = -FLT_MAX;
    const int n4 = (end - start) >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + start);
    for (int i = lane; i < n4; i += 32) {
        float4 f = __ldg(x4 + i);
        lmax = fmaxf(lmax, fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w)));
    }
    const int tail_i = start + (n4 << 2) + lane;
    if (tail_i < end) lmax = fmaxf(lmax, __ldg(x + tail_i));

    // K-th largest of 32 lane maxes is GUARANTEED <= chunk's true K-th largest!
    float sorted_m = lmax;
    warp_bitonic_desc32(sorted_m);
    const float thresh = __shfl_sync(0xFFFFFFFFu, sorted_m, K - 1);

    // Pass 2: collect all elements strictly > thresh in SMEM (converged loop over i0 += 32!)
    __shared__ float   sm_v[64];
    __shared__ int32_t sm_i[64];
    int cnt = 0;
    bool overflow = false;

    auto push_gt = [&](float v, int32_t idx) {
        bool hit = (v > thresh);
        uint32_t m = __ballot_sync(0xFFFFFFFFu, hit);
        if (m) {
            int total = __popc(m);
            if (cnt + total <= 64) {
                int rank = __popc(m & ((1u << lane) - 1u));
                if (hit) { sm_v[cnt + rank] = v; sm_i[cnt + rank] = idx; }
                cnt += total;
            } else {
                overflow = true;
            }
        }
    };

    for (int i0 = 0; i0 < n4 && !overflow; i0 += 32) {
        int i = i0 + lane;
        float4 f = (i < n4) ? __ldg(x4 + i) : make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
        int base = (i < n4) ? (start + (i << 2)) : 0x7ffffff0;
        push_gt(f.x, base + 0);
        push_gt(f.y, base + 1);
        push_gt(f.z, base + 2);
        push_gt(f.w, base + 3);
    }
    if (!overflow) {
        push_gt((tail_i < end) ? __ldg(x + tail_i) : -FLT_MAX, (tail_i < end) ? tail_i : 0x7fffffff);
    }

    if (overflow) {
        // Rare adversarial fallback (>64 elements strictly > thresh): exact K-pass warp scan over L1-hot chunk!
        float prev_v = FLT_MAX;
        int32_t prev_i = -1;
        for (int k = 0; k < K; ++k) {
            float bv = -FLT_MAX;
            int32_t bi = 0x7fffffff;
            auto consider = [&](float v, int32_t idx) {
                if ((v < prev_v || (v == prev_v && idx > prev_i)) &&
                    (v > bv || (v == bv && idx < bi))) {
                    bv = v; bi = idx;
                }
            };
            for (int i = lane; i < n4; i += 32) {
                float4 f = __ldg(x4 + i);
                int base = start + (i << 2);
                consider(f.x, base + 0); consider(f.y, base + 1);
                consider(f.z, base + 2); consider(f.w, base + 3);
            }
            if (tail_i < end) consider(__ldg(x + tail_i), tail_i);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { pv[k] = bv; pi[k] = bi; }
            prev_v = bv; prev_i = bi;
        }
        return;
    }

    // If fewer than K strictly > thresh, collect the smallest-index elements == thresh until cnt >= K!
    if (cnt < K) {
        auto push_eq = [&](float v, int32_t idx) {
            if (cnt >= K) return;
            bool hit = (v == thresh && idx < end);
            uint32_t m = __ballot_sync(0xFFFFFFFFu, hit);
            if (m) {
                int rank = __popc(m & ((1u << lane) - 1u));
                if (hit && cnt + rank < K) { sm_v[cnt + rank] = v; sm_i[cnt + rank] = idx; }
                cnt = min(K, cnt + __popc(m));
            }
        };
        for (int i0 = 0; i0 < n4 && cnt < K; i0 += 32) {
            int i = i0 + lane;
            float4 f = (i < n4) ? __ldg(x4 + i) : make_float4(-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX);
            int base = (i < n4) ? (start + (i << 2)) : 0x7ffffff0;
            push_eq(f.x, base + 0);
            push_eq(f.y, base + 1);
            push_eq(f.z, base + 2);
            push_eq(f.w, base + 3);
        }
        if (cnt < K) {
            push_eq((tail_i < end) ? __ldg(x + tail_i) : -FLT_MAX, (tail_i < end) ? tail_i : 0x7fffffff);
        }
    }
    __syncwarp(0xFFFFFFFFu);

    // Extract exact top-K from <= 64 SMEM candidates via pure warp shuffles (0 barriers!)
    float cv0   = (lane < cnt) ? sm_v[lane] : -FLT_MAX;
    int32_t ci0 = (lane < cnt) ? sm_i[lane] : 0x7fffffff;
    float cv1   = (lane + 32 < cnt) ? sm_v[lane + 32] : -FLT_MAX;
    int32_t ci1 = (lane + 32 < cnt) ? sm_i[lane + 32] : 0x7fffffff;

    for (int k = 0; k < K; ++k) {
        bool pick1 = (cv1 > cv0 || (cv1 == cv0 && ci1 < ci0));
        float bv   = pick1 ? cv1 : cv0;
        int32_t bi = pick1 ? ci1 : ci0;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { pv[k] = bv; pi[k] = bi; }
        if (ci0 == bi) { cv0 = -FLT_MAX; ci0 = 0x7fffffff; }
        if (ci1 == bi) { cv1 = -FLT_MAX; ci1 = 0x7fffffff; }
    }
}

__global__ void k_topk_stage2_128(const float* __restrict__ part_v,
                                  const int32_t* __restrict__ part_i,
                                  int32_t* __restrict__ out_ids,
                                  float* __restrict__ out_vals,
                                  int K) {
    const int row  = blockIdx.x;
    const int b    = threadIdx.x; // 0..127
    const int lane = b & 31, wid = b >> 5;
    const float* pv   = part_v + (size_t)row * kFastTopKBlocks * K;
    const int32_t* pi = part_i + (size_t)row * kFastTopKBlocks * K;
    int cur = 0;
    __shared__ float sv[4];
    __shared__ int32_t si[4];
    __shared__ int32_t win_i;
    for (int k = 0; k < K; ++k) {
        float bv   = (cur < K) ? pv[b * K + cur] : -FLT_MAX;
        int32_t bi = (cur < K) ? pi[b * K + cur] : 0x7fffffff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 4) ? sv[lane] : -FLT_MAX;
            bi = (lane < 4) ? si[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                out_vals[(size_t)row * K + k] = bv;
                out_ids[(size_t)row * K + k]  = bi;
                win_i = bi;
            }
        }
        __syncthreads();
        if (cur < K && pi[b * K + cur] == win_i) ++cur;
    }
}

// Legacy fallback for small V or non-multiple-of-4 V
// Grid = (kTopKBlocks=64, M), Block = 512 -> each thread owns <= 8 elems (2 float4) in 8 pure scalar regs!
__global__ void k_topk_stage1_f4(const float* __restrict__ logits,
                                 float* __restrict__ part_v,
                                 int32_t* __restrict__ part_i,
                                 int V, int K) {
    const int row   = blockIdx.y;
    const int bid   = blockIdx.x;
    const int chunk = (((V + kTopKBlocks - 1) / kTopKBlocks) + 3) & ~3;
    const int start = bid * chunk;
    const int end   = min(V, start + chunk);
    const float* x  = logits + (size_t)row * V;

    const int b0 = start + threadIdx.x * 4;
    const int b1 = start + (threadIdx.x + 512) * 4;
    float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
    float v4 = -FLT_MAX, v5 = -FLT_MAX, v6 = -FLT_MAX, v7 = -FLT_MAX;
    if (b0 + 3 < end) {
        float4 f = __ldg(reinterpret_cast<const float4*>(x + b0));
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else if (b0 < end) {
        if (b0 + 0 < end) v0 = __ldg(x + b0 + 0);
        if (b0 + 1 < end) v1 = __ldg(x + b0 + 1);
        if (b0 + 2 < end) v2 = __ldg(x + b0 + 2);
    }
    if (b1 + 3 < end) {
        float4 f = __ldg(reinterpret_cast<const float4*>(x + b1));
        v4 = f.x; v5 = f.y; v6 = f.z; v7 = f.w;
    } else if (b1 < end) {
        if (b1 + 0 < end) v4 = __ldg(x + b1 + 0);
        if (b1 + 1 < end) v5 = __ldg(x + b1 + 1);
        if (b1 + 2 < end) v6 = __ldg(x + b1 + 2);
    }

    auto find_local_max = [&](float& bv, int32_t& bi) {
        bv = -FLT_MAX; bi = 0x7fffffff;
        auto pick = [&](float vv, int32_t ii) {
            if (vv > bv || (vv == bv && ii < bi)) { bv = vv; bi = ii; }
        };
        pick(v0, b0 + 0); pick(v1, b0 + 1); pick(v2, b0 + 2); pick(v3, b0 + 3);
        pick(v4, b1 + 0); pick(v5, b1 + 1); pick(v6, b1 + 2); pick(v7, b1 + 3);
    };

    float my_v; int32_t my_i;
    find_local_max(my_v, my_i);

    __shared__ float sv[16];
    __shared__ int32_t si[16];
    __shared__ int32_t win_i;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;

    float* pv = part_v + ((size_t)row * kTopKBlocks + bid) * K;
    int32_t* pi = part_i + ((size_t)row * kTopKBlocks + bid) * K;

    for (int out_k = 0; out_k < K; ++out_k) {
        float bv = my_v;
        int32_t bi = my_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 16) ? sv[lane] : -FLT_MAX;
            bi = (lane < 16) ? si[lane] : 0x7fffffff;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                pv[out_k] = bv;
                pi[out_k] = bi;
                win_i = bi;
            }
        }
        __syncthreads();
        if (my_i == win_i) {
            if (b0 + 0 == win_i) v0 = -FLT_MAX;
            if (b0 + 1 == win_i) v1 = -FLT_MAX;
            if (b0 + 2 == win_i) v2 = -FLT_MAX;
            if (b0 + 3 == win_i) v3 = -FLT_MAX;
            if (b1 + 0 == win_i) v4 = -FLT_MAX;
            if (b1 + 1 == win_i) v5 = -FLT_MAX;
            if (b1 + 2 == win_i) v6 = -FLT_MAX;
            if (b1 + 3 == win_i) v7 = -FLT_MAX;
            find_local_max(my_v, my_i);
        }
    }
}

__global__ void k_topk_stage1(const float* __restrict__ logits,
                              float* __restrict__ part_v,
                              int32_t* __restrict__ part_i,
                              int V, int K) {
    const int row = blockIdx.y;
    const int bid = blockIdx.x;
    const int chunk = (V + kTopKBlocks - 1) / kTopKBlocks;
    const int start = bid * chunk;
    const int end   = min(V, start + chunk);
    const float* x  = logits + (size_t)row * V;

    // Maintain local sorted top-K + scalar threshold register to reject 99.9% of logits with 0 lmem reads!
    float lv[16];
    int32_t li[16];
    for (int k = 0; k < K; ++k) { lv[k] = -FLT_MAX; li[k] = -1; }
    float kth_v = -FLT_MAX;

    for (int i = start + threadIdx.x; i < end; i += blockDim.x) {
        float v = __ldg(x + i);
        if (v > kth_v) {
            int pos = K - 1;
            while (pos > 0 && (v > lv[pos - 1] || (v == lv[pos - 1] && i < li[pos - 1]))) {
                lv[pos] = lv[pos - 1];
                li[pos] = li[pos - 1];
                --pos;
            }
            lv[pos] = v;
            li[pos] = i;
            kth_v = lv[K - 1];
        }
    }

    // Store each thread's local top-K into shared memory and let warp 0 merge?
    // Even faster: iterative block-max extraction K times using shared reduction!
    // Each thread tracks a cursor into its own sorted lv[0..K-1].
    int cur = 0;
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    __shared__ int winner_tid;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;

    float* pv = part_v + ((size_t)row * kTopKBlocks + bid) * K;
    int32_t* pi = part_i + ((size_t)row * kTopKBlocks + bid) * K;

    for (int out_k = 0; out_k < K; ++out_k) {
        float my_v = (cur < K) ? lv[cur] : -FLT_MAX;
        int32_t my_i = (cur < K) ? li[cur] : 0x7fffffff;
        int my_t = threadIdx.x;

        float bv = my_v; int32_t bi = my_i; int bt = my_t;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ot = __shfl_xor_sync(0xffffffffu, bt, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bt = ot; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = (bi & 0x7fffffff); }
        __syncthreads();
        if (wid == 0) {
            bv = (lane < 8) ? sv[lane] : -FLT_MAX;
            bi = (lane < 8) ? si[lane] : 0x7fffffff;
            int bw = lane;
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                int ow = __shfl_xor_sync(0xffffffffu, bw, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bw = ow; }
            }
            if (lane == 0) {
                pv[out_k] = bv;
                pi[out_k] = bi;
                winner_tid = bi; // broadcast winning vocab id
            }
        }
        __syncthreads();
        if (cur < K && li[cur] == winner_tid) ++cur;
    }
}

__global__ void k_topk_stage2(const float* __restrict__ part_v,
                              const int32_t* __restrict__ part_i,
                              int32_t* __restrict__ out_ids,
                              float* __restrict__ out_vals,
                              int K) {
    const int row = blockIdx.x;
    const int total = kTopKBlocks * K;
    const float* pv = part_v + (size_t)row * total;
    const int32_t* pi = part_i + (size_t)row * total;

    // 1 block of 64 threads: thread b owns partition b's sorted K elements
    int cur = 0;
    const int b = threadIdx.x;
    __shared__ float sv[2];
    __shared__ int32_t si[2];
    __shared__ int win_b;
    const int lane = b & 31, wid = b >> 5;

    for (int out_k = 0; out_k < K; ++out_k) {
        float bv = (b < kTopKBlocks && cur < K) ? pv[b * K + cur] : -FLT_MAX;
        int32_t bi = (b < kTopKBlocks && cur < K) ? pi[b * K + cur] : 0x7fffffff;
        int bb = b;
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            int ob = __shfl_xor_sync(0xffffffffu, bb, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; bb = ob; }
        }
        if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float v0 = sv[0], v1 = sv[1];
            int32_t i0 = si[0], i1 = si[1];
            bool pick1 = (v1 > v0 || (v1 == v0 && i1 < i0));
            if (lane == 0) {
                out_vals[(size_t)row * K + out_k] = pick1 ? v1 : v0;
                out_ids[(size_t)row * K + out_k]  = pick1 ? i1 : i0;
                win_b = pick1 ? i1 : i0;
            }
        }
        __syncthreads();
        if (b < kTopKBlocks && cur < K && pi[b * K + cur] == win_b) ++cur;
    }
}

// ============================================================================
// Embedding Lookup + Plain RMSNorm (DFlash2)
// ============================================================================
__global__ void k_embed_lookup(const __nv_bfloat16* __restrict__ table,
                               const int32_t* __restrict__ ids,
                               __nv_bfloat16* __restrict__ out,
                               int T, bool expand_hc4) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int32_t tok = ids[t];
    const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)tok * kHidden);
    const int vecs = kHidden >> 3; // 256 uint4
    for (int i = threadIdx.x; i < vecs; i += blockDim.x) {
        uint4 v = __ldg(src + i);
        if (!expand_hc4) {
            reinterpret_cast<uint4*>(out + (size_t)t * kHidden)[i] = v;
        } else {
            __nv_bfloat16* dst = out + (size_t)t * kHCDim;
#pragma unroll
            for (int s = 0; s < kHC; ++s) {
                reinterpret_cast<uint4*>(dst + s * kHidden)[i] = v;
            }
        }
    }
}

// Vectorized single-pass uint4 RMSNorm for D == 2048 (reads X/residual ONCE into registers!)
template <bool ADD_RESIDUAL>
__global__ void k_rmsnorm_plain_2048_u4(__nv_bfloat16* __restrict__ residual,
                                        const __nv_bfloat16* __restrict__ x,
                                        const __nv_bfloat16* __restrict__ w,
                                        __nv_bfloat16* __restrict__ out) {
    const int row = blockIdx.x;
    const int tx  = threadIdx.x; // 0..255 -> 8 BF16/thread = 2048!
    uint4 xv = __ldg(reinterpret_cast<const uint4*>(x + (size_t)row * kHidden) + tx);
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    float2 f0 = __bfloat1622float2(xp[0]), f1 = __bfloat1622float2(xp[1]);
    float2 f2 = __bfloat1622float2(xp[2]), f3 = __bfloat1622float2(xp[3]);

    if constexpr (ADD_RESIDUAL) {
        uint4* rptr = reinterpret_cast<uint4*>(residual + (size_t)row * kHidden) + tx;
        uint4 rv = *rptr;
        const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        float2 r0 = __bfloat1622float2(rp[0]), r1 = __bfloat1622float2(rp[1]);
        float2 r2 = __bfloat1622float2(rp[2]), r3 = __bfloat1622float2(rp[3]);
        f0.x += r0.x; f0.y += r0.y; f1.x += r1.x; f1.y += r1.y;
        f2.x += r2.x; f2.y += r2.y; f3.x += r3.x; f3.y += r3.y;
        uint4 new_r;
        __nv_bfloat162* nrp = reinterpret_cast<__nv_bfloat162*>(&new_r);
        nrp[0] = __float22bfloat162_rn(f0); nrp[1] = __float22bfloat162_rn(f1);
        nrp[2] = __float22bfloat162_rn(f2); nrp[3] = __float22bfloat162_rn(f3);
        *rptr = new_r;
        // Match exact BF16-rounded residual input to norm
        f0 = __bfloat1622float2(nrp[0]); f1 = __bfloat1622float2(nrp[1]);
        f2 = __bfloat1622float2(nrp[2]); f3 = __bfloat1622float2(nrp[3]);
    }

    float ss = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
               fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
               fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
               fmaf(f3.x, f3.x, f3.y * f3.y)))))));

    __shared__ float smem[8];
    const int lane = tx & 31, wid = tx >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)kHidden + kRmsEps);
    }
    __syncthreads();
    const float inv = smem[0];

    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w) + tx);
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
    float2 w0 = __bfloat1622float2(wp[0]), w1 = __bfloat1622float2(wp[1]);
    float2 w2 = __bfloat1622float2(wp[2]), w3 = __bfloat1622float2(wp[3]);

    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(f0.x * inv * w0.x, f0.y * inv * w0.y);
    op[1] = __floats2bfloat162_rn(f1.x * inv * w1.x, f1.y * inv * w1.y);
    op[2] = __floats2bfloat162_rn(f2.x * inv * w2.x, f2.y * inv * w2.y);
    op[3] = __floats2bfloat162_rn(f3.x * inv * w3.x, f3.y * inv * w3.y);
    reinterpret_cast<uint4*>(out + (size_t)row * kHidden)[tx] = ov;
}

template <bool ADD_RESIDUAL>
__global__ void k_rmsnorm_plain(__nv_bfloat16* __restrict__ residual,
                                const __nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ w,
                                __nv_bfloat16* __restrict__ out,
                                int D) {
    const int row = blockIdx.x;
    const __nv_bfloat16* rx = x + (size_t)row * D;
    __nv_bfloat16* rres = ADD_RESIDUAL ? (residual + (size_t)row * D) : nullptr;
    __nv_bfloat16* rout = out + (size_t)row * D;

    float ss = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = bf16_to_f32(rx[d]);
        if constexpr (ADD_RESIDUAL) {
            v += bf16_to_f32(rres[d]);
            rres[d] = f32_to_bf16(v);
        }
        ss = fmaf(v, v, ss);
    }
    __shared__ float smem[32];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + kRmsEps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = ADD_RESIDUAL ? bf16_to_f32(rres[d]) : bf16_to_f32(rx[d]);
        rout[d] = f32_to_bf16(v * inv * bf16_to_f32(__ldg(w + d)));
    }
}

} // namespace

void nvfp4_quantize_bf16_rowwise(const __nv_bfloat16* src,
                                 uint8_t* dst_codes,
                                 uint8_t* dst_scales,
                                 float* dst_row_s2,
                                 int N, int K,
                                 cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    k_quant_bf16_to_nvfp4_rowwise<<<N, 256, 0, stream>>>(src, dst_codes, dst_scales, dst_row_s2, N, K);
}

void nvfp4_dequant_to_bf16(const uint8_t* codes,
                           const uint8_t* scales,
                           const float* row_s2,
                           __nv_bfloat16* dst,
                           int N, int K,
                           cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const size_t total_blk = (size_t)N * (K >> 4);
    k_dequant_nvfp4_to_bf16<<<(int)((total_blk + 255) / 256), 256, 0, stream>>>(
        codes, scales, row_s2, dst, N, K);
}

void fp8_dequant_to_bf16(const uint8_t* src,
                         const float* row_scale,
                         __nv_bfloat16* dst,
                         int N, int K,
                         cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    if ((K & 15) == 0 && (K >> 4) >= 16) {
        const int blk = ((K >> 4) >= 256) ? 256 : (((K >> 4) >= 128) ? 128 : 64);
        k_dequant_fp8_to_bf16_v8<<<N, blk, 0, stream>>>(src, row_scale, dst, N, K);
    } else {
        const size_t total_u4 = (size_t)N * (K >> 4);
        k_dequant_fp8_to_bf16<<<(int)((total_u4 + 255) / 256), 256, 0, stream>>>(
            src, row_scale, dst, N, K);
    }
}

void bf16_linear(cublasHandle_t cublas,
                 const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                 int M, int N, int K, cudaStream_t stream, bool accumulate) {
    if (M <= 0) return;
    if ((M <= 8 && (K % 8 == 0)) || (M <= 32 && N >= 32 && (K % 32 == 0))) {
        if (accumulate) dispatch_bf16_smallm<true, false>(W, X, Y, M, N, K, stream);
        else            dispatch_bf16_smallm<false, false>(W, X, Y, M, N, K, stream);
        return;
    }
    if (!accumulate && M >= 256 && (M & 15) == 0 &&
        ((N == 256 && K == 8192) || (N == 2 * kSharedFF && K == kHidden))) {
        lt_bf16_gemm_bf16out(W, X, Y, M, N, K, stream);
        return;
    }
    const float alpha = 1.0f;
    const float beta  = accumulate ? 1.0f : 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    // Row-major: Y[M, N] = X[M, K] @ W[N, K]^T  <==>  Col-major: Y^T[N, M] = W[K, N]^T @ X^T[K, M]
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void bf16_linear_f32out(cublasHandle_t cublas,
                        const __nv_bfloat16* W, const __nv_bfloat16* X, float* Y,
                        int M, int N, int K, cudaStream_t stream) {
    if (M <= 0) return;
    if (N == 1 && (K % 8 == 0)) {
        k_bf16_n1_f32out<<<M, 256, 0, stream>>>(W, X, Y, K);
        return;
    }
    if ((M <= 8 && (K % 8 == 0)) || (M <= 32 && N >= 32 && (K % 32 == 0))) {
        dispatch_bf16_smallm<false, true>(W, X, Y, M, N, K, stream);
        return;
    }
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    CUBLAS_CHECK(cublasGemmEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        W, CUDA_R_16BF, K,
        X, CUDA_R_16BF, K,
        &beta,
        Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

LtContext& lt_context() {
    LtManager& m = lt_mgr();
    m.ensure_init();
    return m.ctx;
}

void lt_warmup_prefill_plans(void* ext_tune_buf, size_t ext_tune_bytes) {
    LtManager& m = lt_mgr();
    m.ensure_init();
    // Pre-cache all common Blackwell tcgen05 FP8 dense & QSA sparse plans (eliminates cold first-request JIT!)
    const int dense_shapes[][3] = {
        {48,   8192, 256},  // hc.up (B=6, blk=8 CUDA Graph!)
        {64,   8192, 256},  // hc.up (B=8, blk=8 CUDA Graph!)
        {2048, 8192, 256},  // hc.up (2048)
        {4096, 8192, 256},  // hc.up (4096)
        {48,   8192, 2048}, // gdn.in_proj_qkv, qsa.q_proj (B=6, blk=8)
        {64,   8192, 2048}, // gdn.in_proj_qkv, qsa.q_proj (B=8, blk=8)
        {2048, 8192, 2048}, // gdn.in_proj_qkv, qsa.q_proj
        {4096, 8192, 2048},
        {8192, 8192, 2048},
        {48,   4096, 2048}, // gdn.in_proj_z (B=6, blk=8)
        {64,   4096, 2048}, // gdn.in_proj_z (B=8, blk=8)
        {2048, 4096, 2048}, // gdn.in_proj_z
        {4096, 4096, 2048},
        {8192, 4096, 2048},
        {48,   512,  2048}, // qsa.k_proj, qsa.v_proj (B=6, blk=8)
        {64,   512,  2048}, // qsa.k_proj, qsa.v_proj (B=8, blk=8)
        {2048, 512,  2048}, // qsa.k_proj, qsa.v_proj (shared pre-quantized FP8 X!)
        {4096, 512,  2048},
        {8192, 512,  2048},
        {48,   640,  2048}, // qsa.idx_qk_proj (B=6, blk=8)
        {64,   640,  2048}, // qsa.idx_qk_proj (B=8, blk=8)
        {2048, 640,  2048}, // qsa.idx_qk_proj (shared pre-quantized FP8 X!)
        {4096, 640,  2048},
        {8192, 640,  2048},
        {48,   2048, 4096}, // gdn.out_proj, qsa.o_proj (B=6, blk=8)
        {64,   2048, 4096}, // gdn.out_proj, qsa.o_proj (B=8, blk=8)
        {2048, 2048, 4096}, // gdn.out_proj, qsa.o_proj
        {4096, 2048, 4096},
        {8192, 2048, 4096},
        {48,   8192, 1024}, // ple.key_proj (B=6, blk=8)
        {64,   8192, 1024}, // ple.key_proj (B=8, blk=8)
        {2048, 8192, 1024}, // ple.key_proj
        {4096, 8192, 1024},
        {8192, 8192, 1024},
        {48,   2048, 1024}, // ple.value_proj (B=6, blk=8)
        {64,   2048, 1024}, // ple.value_proj (B=8, blk=8)
        {2048, 2048, 1024}, // ple.value_proj
        {4096, 2048, 1024},
        {8192, 2048, 1024},
        {48,   2048, 2048}, // dflash2.q_proj, o_proj (B=6, blk=8)
        {64,   2048, 2048}, // dflash2.q_proj, o_proj (B=8, blk=8)
        {48,   6144, 2048}, // dflash2.gate_proj, up_proj (B=6, blk=8)
        {64,   6144, 2048}, // dflash2.gate_proj, up_proj (B=8, blk=8)
        {48,   2048, 6144}, // dflash2.down_proj (B=6, blk=8)
        {64,   2048, 6144}, // dflash2.down_proj (B=8, blk=8)
        {48,   2048, 10240}, // dflash2.fc (B=6, blk=8)
        {64,   2048, 10240}, // dflash2.fc (B=8, blk=8)
        {2048, 2048, 10240}, // dflash2.fc
        {4096, 2048, 10240},
        {8192, 2048, 10240},
        {2048, 2048, 512},   // moe.shared_down (2048)
        {4096, 2048, 512},   // moe.shared_down (4096)
        {8192, 2048, 512},   // moe.shared_down (8192)
    };
    // Reuse one single scratch allocation across all large prefill FP8 shapes during warmup autotune!
    const int req_max_chunk = []() {
        const char* e = std::getenv("PICO_MAX_CHUNK");
        return e ? std::min(kMaxChunk, std::max(2048, std::atoi(e))) : kMaxChunk;
    }();
    void* own_tune_buf = nullptr;
    void* tune_buf = nullptr;
    size_t tune_bytes = 0;
    const size_t min_tune_bytes = (req_max_chunk > 8192) ? (448ull << 20) : (192ull << 20);
    if (ext_tune_buf && ext_tune_bytes >= min_tune_bytes) {
        tune_buf = ext_tune_buf;
        tune_bytes = ext_tune_bytes;
        CUDA_CHECK(cudaMemset(tune_buf, 0x38, min_tune_bytes));
    } else if (cudaMalloc(&own_tune_buf, min_tune_bytes) == cudaSuccess) {
        CUDA_CHECK(cudaMemset(own_tune_buf, 0x38, min_tune_bytes));
        tune_buf = own_tune_buf;
        tune_bytes = min_tune_bytes;
    }
    for (const auto& s : dense_shapes) {
        m.get_fp8_plan(s[0], s[1], s[2], /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
    }
    if (req_max_chunk > 8192) {
        const int extra_fp8[][3] = {
            {req_max_chunk, 8192, 2048},
            {req_max_chunk, 4096, 2048},
            {req_max_chunk, 512,  2048},
            {req_max_chunk, 640,  2048},
            {req_max_chunk, 2048, 4096},
            {req_max_chunk, 8192, 1024},
            {req_max_chunk, 2048, 1024},
            {req_max_chunk, 2048, 512},
        };
        for (const auto& s : extra_fp8) {
            m.get_fp8_plan(s[0], s[1], s[2], /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
        }
    }
    const int bf16_shapes[][3] = {
        {256,  256, 8192},
        {320,  256, 8192},
        {384,  256, 8192},
        {448,  256, 8192},
        {512,  256, 8192},
        {640,  256, 8192},
        {768,  256, 8192},
        {896,  256, 8192},
        {1024, 256, 8192},
        {2048, 256, 8192},
        {2048, 2 * kSharedFF, kHidden},
        {4096, 2 * kSharedFF, kHidden},
        {8192, 2 * kSharedFF, kHidden},
        {2048, 512,  2048},
        {2048, 640,  2048},
        {2048, 1664, 2048},
        {4096, 1664, 2048},
        {8192, 512,  2048},
        {8192, 640,  2048},
        {8192, 1664, 2048},
    };
    for (const auto& s : bf16_shapes) {
        m.get_bf16_plan(s[0], s[1], s[2], /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
    }
    if (req_max_chunk > 8192) {
        m.get_bf16_plan(req_max_chunk, 2 * kSharedFF, kHidden, /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
        m.get_bf16_plan(req_max_chunk, 512,  2048, /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
        m.get_bf16_plan(req_max_chunk, 640,  2048, /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
        m.get_bf16_plan(req_max_chunk, 1664, 2048, /*allow_autotune=*/true, tune_buf, tune_buf ? tune_bytes : 0);
    }
    if (own_tune_buf) cudaFree(own_tune_buf);
    // QSA sparse union (M_pad=512/256/128) QK^T & PV plans (N_kv_pad buckets 2048..24576 step 256)
    for (int mp : {512, 256, 128}) {
        for (int nkv = 2048; nkv <= 24576; nkv += 256) {
            m.get_fp8_plan(mp, nkv, 256, /*allow_autotune=*/false);
            m.get_fp8_plan(mp, 256, nkv, /*allow_autotune=*/false);
        }
    }
    // Native NVFP4 MoE GateUp (N=1024, K=2048) & Down (N=2048, K=512) for M_pad=16..4096
    for (int mp = 16; mp <= 4096; mp += 16) {
        m.get_nvfp4_plan(mp, 2 * kMoeFF, kHidden);
        m.get_nvfp4_plan(mp, kHidden, kMoeFF);
    }
    // Pre-warm cuBLAS 13.4+ Grouped NVFP4 heuristics (eliminates ~535ms cold JIT stall on first chunk!)
    if (lt_nvfp4_grouped_supported()) {
        const auto* d_i32 = reinterpret_cast<const int32_t*>(m.ctx.workspace);
        const void* d_ptr = m.ctx.workspace;
        const int grp_G[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 32, 48, 64, 128};
        const int grp_avg[] = {32, 64, 128, 256, 512, 768};
        for (int G : grp_G) {
            for (int avg_b : grp_avg) {
                m.get_nvfp4_grouped_plan(0, G, 2 * kMoeFF, kHidden, avg_b, d_ptr, d_ptr, d_i32, d_i32, d_i32, d_i32, d_i32, d_i32);
                m.get_nvfp4_grouped_plan(64, G, kHidden, kMoeFF, avg_b, d_ptr, d_ptr, d_i32, d_i32, d_i32, d_i32, d_i32, d_i32);
            }
        }
    }
}

void lt_bf16_gemm_bf16out(const __nv_bfloat16* W_bf16,
                          const __nv_bfloat16* X_bf16,
                          __nv_bfloat16* Y_bf16,
                          int M, int N, int K,
                          cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_bf16_plan(M, N, K, /*allow_autotune=*/false);
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, p.desc,
        &alpha,
        W_bf16, p.A,
        X_bf16, p.B,
        &beta,
        Y_bf16, p.C,
        Y_bf16, p.C,
        &p.algo, m.ctx.workspace, m.ctx.workspace_bytes, stream));
}

void lt_fp8_gemm_bf16out(const uint8_t* W_fp8,
                         const uint8_t* X_fp8,
                         __nv_bfloat16* Y_bf16,
                         const float* d_a_scale,
                         const float* d_b_scale,
                         int M_pad, int N, int K,
                         cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_fp8_plan(M_pad, N, K, /*allow_autotune=*/false);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_b_scale, sizeof(d_b_scale)));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, p.desc,
        &alpha,
        W_fp8,  p.A,
        X_fp8,  p.B,
        &beta,
        Y_bf16, p.C,
        Y_bf16, p.C,
        &p.algo, m.ctx.workspace, m.ctx.workspace_bytes, stream));
}

void lt_fp8_gemm_fp8out(const uint8_t* W_fp8,
                        const uint8_t* X_fp8,
                        uint8_t* Y_fp8,
                        const float* d_a_scale,
                        const float* d_b_scale,
                        const float* d_d_scale,
                        int M_pad, int N, int K,
                        cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_fp8_fp8out_plan(M_pad, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_a_scale, sizeof(d_a_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_b_scale, sizeof(d_b_scale)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_D_SCALE_POINTER, &d_d_scale, sizeof(d_d_scale)));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, p.desc,
        &alpha,
        W_fp8,   p.A,
        X_fp8,   p.B,
        &beta,
        nullptr, p.C,
        Y_fp8,   p.D,
        &p.algo, m.ctx.workspace, m.ctx.workspace_bytes, stream));
}

void lt_nvfp4_gemm_bf16out(const uint8_t* W_codes,
                           const uint8_t* W_scales,
                           const uint8_t* X_codes,
                           const uint8_t* X_scales,
                           __nv_bfloat16* Y_bf16,
                           int M_pad, int N, int K,
                           cudaStream_t stream) {
    lt_nvfp4_gemm_bf16out_slot(0, W_codes, W_scales, X_codes, X_scales, Y_bf16, M_pad, N, K, stream);
}

void lt_nvfp4_gemm_bf16out_slot(int slot,
                                const uint8_t* W_codes,
                                const uint8_t* W_scales,
                                const uint8_t* X_codes,
                                const uint8_t* X_scales,
                                __nv_bfloat16* Y_bf16,
                                int M_pad, int N, int K,
                                cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_nvfp4_plan(M_pad, N, K);
    const int s = slot & (LtManager::kNvfp4Slots - 1);
    cublasLtMatmulDesc_t desc = m.nvfp4_slot_desc[s];
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scales, sizeof(W_scales)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scales, sizeof(X_scales)));
    void* ws_ptr = static_cast<uint8_t*>(m.ctx.workspace) + (size_t)s * LtManager::kNvfp4SlotWs;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, desc,
        &alpha,
        W_codes, p.A,
        X_codes, p.B,
        &beta,
        Y_bf16,  p.C,
        Y_bf16,  p.C,
        &p.algo, ws_ptr, LtManager::kNvfp4SlotWs, stream));
}

bool lt_nvfp4_grouped_supported() {
    static const bool supported = []() {
        const size_t ver = cublasLtGetVersion();
        return ver >= 130400; // cuBLAS 13.4.0+ (CUDA 13.2 Update 1+) adds CC 10.x/11.0 Grouped NVFP4 VEC16_UE4M3!
    }();
    return supported;
}

void lt_nvfp4_grouped_gemm_bf16out(int slot,
                                   int G, int N, int K, int avg_m,
                                   const void* const* d_A_ptrs,
                                   const void* const* d_As_ptrs,
                                   const void* const* d_B_ptrs,
                                   const void* const* d_Bs_ptrs,
                                   void* const* d_D_ptrs,
                                   const int32_t* d_m_arr,
                                   const int32_t* d_n_arr,
                                   const int32_t* d_k_arr,
                                   const int32_t* d_lda_arr,
                                   const int32_t* d_ldb_arr,
                                   const int32_t* d_ldd_arr,
                                   cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtGroupedPlan& gp = m.get_nvfp4_grouped_plan(
        slot, G, N, K, avg_m,
        static_cast<const void*>(d_As_ptrs), static_cast<const void*>(d_Bs_ptrs),
        d_m_arr, d_n_arr, d_k_arr, d_lda_arr, d_ldb_arr, d_ldd_arr);
    const float alpha = 1.0f, beta = 0.0f;
    void* ws_ptr = static_cast<uint8_t*>(m.ctx.workspace) + (size_t)(slot & 7) * LtManager::kNvfp4SlotWs;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, gp.desc,
        &alpha,
        d_A_ptrs, gp.A,
        d_B_ptrs, gp.B,
        &beta,
        nullptr,  gp.D,
        const_cast<void**>(d_D_ptrs), gp.D,
        &gp.algo, ws_ptr, LtManager::kNvfp4SlotWs, stream));
}

bool dense_linear(cublasHandle_t cublas,
                  const DenseMat& W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, __nv_bfloat16* fp8_dequant_scratch, cudaStream_t stream,
                  bool accumulate, bool skip_row_scale, bool precomputed_amax, bool out_padded16) {
    if (M <= 0) return false;
    if (W.dtype == DenseDType::BF16) {
        bf16_linear(cublas, W.bf16, X, Y, M, W.N, W.K, stream, accumulate);
        return false;
    }
    if (W.dtype == DenseDType::NVFP4) {
        if (M <= 64 && (W.K % 64 == 0)) {
            if (accumulate) dispatch_nvfp4_smallm<true, false>(W, X, Y, M, stream);
            else            dispatch_nvfp4_smallm<false, false>(W, X, Y, M, stream);
            return false;
        }
        // Prefill fallback (M > 64, e.g. dflash2_materialize_ctx_kv on prompt tail): dequant to scratch + BF16 cuBLAS
        size_t total_blk = (size_t)W.N * (W.K >> 4);
        k_dequant_nvfp4_to_bf16<<<(int)((total_blk + 255) / 256), 256, 0, stream>>>(
            W.nvfp4_codes, W.nvfp4_scales, W.row_scale, fp8_dequant_scratch, W.N, W.K);
        bf16_linear(cublas, fp8_dequant_scratch, X, Y, M, W.N, W.K, stream, accumulate);
        return false;
    }
    if ((M <= 8 && (W.K % 16 == 0)) || (M <= 64 && W.N >= 64 && (W.K % 64 == 0))) {
        if (accumulate) dispatch_fp8_smallm<true, false>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_dequant_scratch, stream);
        else            dispatch_fp8_smallm<false, false>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_dequant_scratch, stream);
        return false;
    }

    // Blackwell tcgen05 cuBLASLt FP8 (249 TFLOPS!) for compute-heavy matrices (or skip_row_scale large N).
    // Roofline check: avoid quantizing huge X when W is tiny (e.g. hc.down [256, 8192] or shared_expert [512, 2048]).
    static const int dense_fp8_smallw = []() {
        const char* e = std::getenv("PICO_DENSE_FP8_SMALLW");
        return e ? std::atoi(e) : 0;
    }();
    const bool use_lt_fp8 =
        (M >= 65) && ((W.N & 15) == 0) && ((W.K & 15) == 0) &&
        (((size_t)W.N * (size_t)W.K >= (size_t)2048 * 2048) || (skip_row_scale && W.N >= 2048) ||
         (dense_fp8_smallw && M >= 1024 && (size_t)W.N * (size_t)W.K >= (size_t)256 * 4096));

    if (use_lt_fp8 && fp8_dequant_scratch != nullptr) {
        const int M_pad = (M + 15) & ~15;
        const size_t x_fp8_bytes = ((size_t)M_pad * W.K + 255ull) & ~255ull;
        const bool direct_out = ((M == M_pad) || out_padded16) && !accumulate;
        const size_t y_tmp_bytes = direct_out ? 0ull : ((size_t)M_pad * W.N * 2);
        // Fits comfortably in 192 MiB ws_fp8_dequant_!
        if (x_fp8_bytes + y_tmp_bytes <= kFp8ScratchBytes) {
            LtContext& ctx = lt_context();
            uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(fp8_dequant_scratch);
            __nv_bfloat16* y_gemm = direct_out
                ? Y
                : reinterpret_cast<__nv_bfloat16*>(x_fp8 + x_fp8_bytes);

            const size_t valid_v8 = (size_t)M * (W.K >> 4);
            const size_t total_v8 = (size_t)M_pad * (W.K >> 4);
            if (!precomputed_amax) {
                k_amax_bf16_v8<<<kAmaxBlocks, 256, 0, stream>>>(X, ctx.d_part_amax, valid_v8);
            }
            int g2 = (int)std::min<size_t>(4096, (total_v8 + 255) / 256);
            k_bf16_to_fp8_v8<<<g2, 256, 0, stream>>>(X, x_fp8, ctx.d_part_amax, ctx.d_x_scale, M, M_pad, W.K);

            lt_fp8_gemm_bf16out(W.fp8, x_fp8, y_gemm, ctx.d_one, ctx.d_x_scale, M_pad, W.N, W.K, stream);

            if (direct_out && skip_row_scale) {
                return true; // Caller applies W.row_scale[n] in its fused consumer kernel!
            }
            const int blk3 = ((W.N >> 4) >= 256) ? 256 : 128;
            if (accumulate) {
                k_apply_col_scale_bf16_v8<true><<<M, blk3, 0, stream>>>(y_gemm, W.row_scale, Y, M, W.N);
            } else {
                k_apply_col_scale_bf16_v8<false><<<M, blk3, 0, stream>>>(y_gemm, W.row_scale, Y, M, W.N);
            }
            return false;
        }
    }

    // Fallback for small-W/bandwidth-bound prefill shapes (hc.down, shared_expert, qsa.k/v, or M=9..63):
    // fast vectorized 256-bit v8 dequant to scratch BF16 + cuBLAS BF16 Tensor Core!
    fp8_dequant_to_bf16(W.fp8, W.row_scale, fp8_dequant_scratch, W.N, W.K, stream);
    bf16_linear(cublas, fp8_dequant_scratch, X, Y, M, W.N, W.K, stream, accumulate);
    return false;
}

bool dense_quantize_x_fp8(const __nv_bfloat16* X,
                          int M, int K,
                          __nv_bfloat16* fp8_scratch,
                          Fp8QuantAct& out,
                          cudaStream_t stream,
                          bool precomputed_amax) {
    out = Fp8QuantAct{};
    if (M < 65 || (K & 15) != 0 || fp8_scratch == nullptr) return false;
    const int M_pad = (M + 15) & ~15;
    const size_t x_fp8_bytes = ((size_t)M_pad * K + 255ull) & ~255ull;
    constexpr size_t kScratchCap = kFp8ScratchBytes;
    if (x_fp8_bytes >= kScratchCap) return false;

    LtContext& ctx = lt_context();
    uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(fp8_scratch);
    const size_t valid_v8 = (size_t)M * (K >> 4);
    const size_t total_v8 = (size_t)M_pad * (K >> 4);
    if (!precomputed_amax) {
        k_amax_bf16_v8<<<kAmaxBlocks, 256, 0, stream>>>(X, ctx.d_part_amax, valid_v8);
    }
    int g2 = (int)std::min<size_t>(4096, (total_v8 + 255) / 256);
    k_bf16_to_fp8_v8<<<g2, 256, 0, stream>>>(X, x_fp8, ctx.d_part_amax, ctx.d_x_scale, M, M_pad, K);

    out.x_fp8 = x_fp8;
    out.d_x_scale = ctx.d_x_scale;
    out.tail_scratch = reinterpret_cast<__nv_bfloat16*>(x_fp8 + x_fp8_bytes);
    out.tail_bytes = kScratchCap - x_fp8_bytes;
    out.M = M;
    out.M_pad = M_pad;
    out.K = K;
    return true;
}

bool dense_linear_prequant_fp8(cublasHandle_t cublas,
                               const DenseMat& W,
                               const Fp8QuantAct& qx,
                               const __nv_bfloat16* X_bf16_fallback,
                               __nv_bfloat16* Y,
                               cudaStream_t stream,
                               bool accumulate,
                               bool skip_row_scale,
                               bool out_padded16) {
    if (qx.M <= 0) return false;
    static const int dense_fp8_preq_smallw = []() {
        const char* e = std::getenv("PICO_DENSE_FP8_SMALLW");
        return e ? std::atoi(e) : 0;
    }();
    const bool use_lt_fp8 =
        (qx.M >= 65) && ((W.N & 15) == 0) && ((W.K & 15) == 0) &&
        (((size_t)W.N * (size_t)W.K >= (size_t)2048 * 2048) || (skip_row_scale && W.N >= 2048) ||
         (dense_fp8_preq_smallw && qx.M >= 512 && W.N >= 256));
    if (use_lt_fp8 && W.dtype == DenseDType::FP8 && qx.x_fp8 != nullptr && W.K == qx.K) {
        const bool direct_out = ((qx.M == qx.M_pad) || out_padded16) && !accumulate;
        const size_t y_tmp_bytes = direct_out ? 0ull : ((size_t)qx.M_pad * W.N * 2);
        if (y_tmp_bytes <= qx.tail_bytes) {
            LtContext& ctx = lt_context();
            __nv_bfloat16* y_gemm = direct_out ? Y : qx.tail_scratch;
            lt_fp8_gemm_bf16out(W.fp8, qx.x_fp8, y_gemm, ctx.d_one, qx.d_x_scale, qx.M_pad, W.N, W.K, stream);
            if (direct_out && skip_row_scale) return true;
            const int blk3 = ((W.N >> 4) >= 256) ? 256 : 128;
            if (accumulate) {
                k_apply_col_scale_bf16_v8<true><<<qx.M, blk3, 0, stream>>>(y_gemm, W.row_scale, Y, qx.M, W.N);
            } else {
                k_apply_col_scale_bf16_v8<false><<<qx.M, blk3, 0, stream>>>(y_gemm, W.row_scale, Y, qx.M, W.N);
            }
            return false;
        }
    }
    return dense_linear(cublas, W, X_bf16_fallback, Y, qx.M, qx.tail_scratch, stream, accumulate, skip_row_scale, false, out_padded16);
}

bool dense_linear_silu_div4_smallm(const DenseMat& W,
                                   const __nv_bfloat16* X,
                                   __nv_bfloat16* Y,
                                   int M,
                                   __nv_bfloat16* fp8_scratch,
                                   cudaStream_t stream) {
    if (W.dtype != DenseDType::FP8 || M <= 0 || M > 64) return false;
    if (M == 1 && W.N <= 640 && W.K >= 1024 && (W.K % 16 == 0)) {
        dispatch_fp8_smallm<false, false, true>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_scratch, stream);
        return true;
    }
    if (M >= 2 && W.N >= 64 && W.K >= 512 && (W.K % 64 == 0)) {
        dispatch_fp8_smallm<false, false, true>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_scratch, stream);
        return true;
    }
    return false;
}

bool dense_linear_silu_gate_up_smallm(const DenseMat& W_gate,
                                      const DenseMat& W_up,
                                      const __nv_bfloat16* X,
                                      __nv_bfloat16* Y,
                                      int M,
                                      cudaStream_t stream) {
    if (W_gate.N != W_up.N || W_gate.K != W_up.K || M <= 0 || M > 64) return false;
    const int N = W_gate.N, K = W_gate.K;
    if (W_gate.dtype == DenseDType::NVFP4 && W_up.dtype == DenseDType::NVFP4) {
        if (M == 1 && (K % 64 == 0)) {
            k_nvfp4_m1_silu_gate_up<<<(N + 7) / 8, 256, 0, stream>>>(
                W_gate.nvfp4_codes, W_gate.nvfp4_scales, W_gate.row_scale,
                W_up.nvfp4_codes,   W_up.nvfp4_scales,   W_up.row_scale,
                X, Y, N, K);
            return true;
        }
        if (M >= 2 && N >= 64 && K >= 1024 && (K % 256 == 0)) {
            dim3 g((N + 15) / 16);
            if (M <= 8)       k_nvfp4_mma_f16_splitk_silu_gate_up<1, 4><<<g, 128, 0, stream>>>(W_gate.nvfp4_codes, W_gate.nvfp4_scales, W_gate.row_scale, W_up.nvfp4_codes, W_up.nvfp4_scales, W_up.row_scale, X, Y, M, N, K);
            else if (M <= 16) k_nvfp4_mma_f16_splitk_silu_gate_up<2, 4><<<g, 128, 0, stream>>>(W_gate.nvfp4_codes, W_gate.nvfp4_scales, W_gate.row_scale, W_up.nvfp4_codes, W_up.nvfp4_scales, W_up.row_scale, X, Y, M, N, K);
            else if (M <= 32) k_nvfp4_mma_f16_splitk_silu_gate_up<4, 4><<<g, 128, 0, stream>>>(W_gate.nvfp4_codes, W_gate.nvfp4_scales, W_gate.row_scale, W_up.nvfp4_codes, W_up.nvfp4_scales, W_up.row_scale, X, Y, M, N, K);
            else              k_nvfp4_mma_f16_splitk_silu_gate_up<8, 4><<<g, 128, 0, stream>>>(W_gate.nvfp4_codes, W_gate.nvfp4_scales, W_gate.row_scale, W_up.nvfp4_codes, W_up.nvfp4_scales, W_up.row_scale, X, Y, M, N, K);
            return true;
        }
        return false;
    }
    if (W_gate.dtype != DenseDType::FP8 || W_up.dtype != DenseDType::FP8) return false;
    if (M == 1 && (K % 16 == 0)) {
        k_fp8_m1_silu_gate_up<<<(N + 7) / 8, 256, 0, stream>>>(
            W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, N, K);
        return true;
    }
    if (M >= 2 && N >= 64 && K >= 512 && (K % 64 == 0)) {
        dim3 g((N + 15) / 16);
        if (M <= 8)       k_fp8_mma_f16_splitk_silu_gate_up<1, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        else if (M <= 16) k_fp8_mma_f16_splitk_silu_gate_up<2, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        else if (M <= 32) k_fp8_mma_f16_splitk_silu_gate_up<4, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        else              k_fp8_mma_f16_splitk_silu_gate_up<8, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        return true;
    }
    return false;
}

bool dense_linear_2way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream) {
    if (M <= 0 || M > 64) return false;
    const int K = W0.K;
    if (W0.dtype != DenseDType::FP8 || W1.dtype != DenseDType::FP8) return false;
    if (W1.K != K || K < 512 || (K % 64 != 0)) return false;
    FusedProjDesc desc{};
    desc.n_way = 2;
    desc.W[0] = W0.fp8; desc.sc[0] = W0.row_scale; desc.Y[0] = Y0; desc.N[0] = W0.N;
    desc.W[1] = W1.fp8; desc.sc[1] = W1.row_scale; desc.Y[1] = Y1; desc.N[1] = W1.N;
    if (M == 1) {
        desc.cta_end[0] = (W0.N + 7) / 8;
        desc.cta_end[1] = desc.cta_end[0] + (W1.N + 7) / 8;
        k_fp8_multi_m1<<<desc.cta_end[1], 256, 0, stream>>>(desc, X, K);
        return true;
    }
    desc.cta_end[0] = (W0.N + 15) / 16;
    desc.cta_end[1] = desc.cta_end[0] + (W1.N + 15) / 16;
    if (M <= 8)       k_fp8_multi_mma_splitk8<1><<<desc.cta_end[1], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 16) k_fp8_multi_mma_splitk8<2><<<desc.cta_end[1], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 32) k_fp8_multi_mma_splitk8<4><<<desc.cta_end[1], 256, 0, stream>>>(desc, X, M, K);
    else              k_fp8_multi_mma_splitk8<8><<<desc.cta_end[1], 256, 0, stream>>>(desc, X, M, K);
    return true;
}

bool dense_linear_3way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream) {
    if (M <= 0 || M > 64) return false;
    const int K = W0.K;
    if (W0.dtype == DenseDType::NVFP4 && W1.dtype == DenseDType::NVFP4 && W2.dtype == DenseDType::NVFP4) {
        if (W1.K != K || W2.K != K || K < 1024 || (K % 256 != 0)) return false;
        FusedNvfp4ProjDesc desc{};
        desc.n_way = 3;
        desc.codes[0] = W0.nvfp4_codes; desc.scales[0] = W0.nvfp4_scales; desc.sc[0] = W0.row_scale; desc.Y[0] = Y0; desc.N[0] = W0.N;
        desc.codes[1] = W1.nvfp4_codes; desc.scales[1] = W1.nvfp4_scales; desc.sc[1] = W1.row_scale; desc.Y[1] = Y1; desc.N[1] = W1.N;
        desc.codes[2] = W2.nvfp4_codes; desc.scales[2] = W2.nvfp4_scales; desc.sc[2] = W2.row_scale; desc.Y[2] = Y2; desc.N[2] = W2.N;
        if (M == 1) {
            desc.cta_end[0] = (W0.N + 7) / 8;
            desc.cta_end[1] = desc.cta_end[0] + (W1.N + 7) / 8;
            desc.cta_end[2] = desc.cta_end[1] + (W2.N + 7) / 8;
            k_nvfp4_multi_m1<<<desc.cta_end[2], 256, 0, stream>>>(desc, X, K);
            return true;
        }
        desc.cta_end[0] = (W0.N + 15) / 16;
        desc.cta_end[1] = desc.cta_end[0] + (W1.N + 15) / 16;
        desc.cta_end[2] = desc.cta_end[1] + (W2.N + 15) / 16;
        if (M <= 8)       k_nvfp4_multi_mma_splitk4<1><<<desc.cta_end[2], 128, 0, stream>>>(desc, X, M, K);
        else if (M <= 16) k_nvfp4_multi_mma_splitk4<2><<<desc.cta_end[2], 128, 0, stream>>>(desc, X, M, K);
        else if (M <= 32) k_nvfp4_multi_mma_splitk4<4><<<desc.cta_end[2], 128, 0, stream>>>(desc, X, M, K);
        else              k_nvfp4_multi_mma_splitk4<8><<<desc.cta_end[2], 128, 0, stream>>>(desc, X, M, K);
        return true;
    }
    if (W0.dtype != DenseDType::FP8 || W1.dtype != DenseDType::FP8 || W2.dtype != DenseDType::FP8) return false;
    if (W1.K != K || W2.K != K || K < 512 || (K % 64 != 0)) return false;
    FusedProjDesc desc{};
    desc.n_way = 3;
    desc.W[0] = W0.fp8; desc.sc[0] = W0.row_scale; desc.Y[0] = Y0; desc.N[0] = W0.N;
    desc.W[1] = W1.fp8; desc.sc[1] = W1.row_scale; desc.Y[1] = Y1; desc.N[1] = W1.N;
    desc.W[2] = W2.fp8; desc.sc[2] = W2.row_scale; desc.Y[2] = Y2; desc.N[2] = W2.N;
    if (M == 1) {
        desc.cta_end[0] = (W0.N + 7) / 8;
        desc.cta_end[1] = desc.cta_end[0] + (W1.N + 7) / 8;
        desc.cta_end[2] = desc.cta_end[1] + (W2.N + 7) / 8;
        k_fp8_multi_m1<<<desc.cta_end[2], 256, 0, stream>>>(desc, X, K);
        return true;
    }
    desc.cta_end[0] = (W0.N + 15) / 16;
    desc.cta_end[1] = desc.cta_end[0] + (W1.N + 15) / 16;
    desc.cta_end[2] = desc.cta_end[1] + (W2.N + 15) / 16;
    if (M <= 8)       k_fp8_multi_mma_splitk8<1><<<desc.cta_end[2], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 16) k_fp8_multi_mma_splitk8<2><<<desc.cta_end[2], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 32) k_fp8_multi_mma_splitk8<4><<<desc.cta_end[2], 256, 0, stream>>>(desc, X, M, K);
    else              k_fp8_multi_mma_splitk8<8><<<desc.cta_end[2], 256, 0, stream>>>(desc, X, M, K);
    return true;
}

bool dense_linear_4way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const DenseMat& W3, __nv_bfloat16* Y3,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream) {
    if (M <= 0 || M > 64) return false;
    if (W0.dtype != DenseDType::FP8 || W1.dtype != DenseDType::FP8 ||
        W2.dtype != DenseDType::FP8 || W3.dtype != DenseDType::FP8) return false;
    const int K = W0.K;
    if (W1.K != K || W2.K != K || W3.K != K || K < 512 || (K % 64 != 0)) return false;
    FusedProjDesc desc{};
    desc.n_way = 4;
    desc.W[0] = W0.fp8; desc.sc[0] = W0.row_scale; desc.Y[0] = Y0; desc.N[0] = W0.N;
    desc.W[1] = W1.fp8; desc.sc[1] = W1.row_scale; desc.Y[1] = Y1; desc.N[1] = W1.N;
    desc.W[2] = W2.fp8; desc.sc[2] = W2.row_scale; desc.Y[2] = Y2; desc.N[2] = W2.N;
    desc.W[3] = W3.fp8; desc.sc[3] = W3.row_scale; desc.Y[3] = Y3; desc.N[3] = W3.N;
    if (M == 1) {
        desc.cta_end[0] = (W0.N + 7) / 8;
        desc.cta_end[1] = desc.cta_end[0] + (W1.N + 7) / 8;
        desc.cta_end[2] = desc.cta_end[1] + (W2.N + 7) / 8;
        desc.cta_end[3] = desc.cta_end[2] + (W3.N + 7) / 8;
        k_fp8_multi_m1<<<desc.cta_end[3], 256, 0, stream>>>(desc, X, K);
        return true;
    }
    desc.cta_end[0] = (W0.N + 15) / 16;
    desc.cta_end[1] = desc.cta_end[0] + (W1.N + 15) / 16;
    desc.cta_end[2] = desc.cta_end[1] + (W2.N + 15) / 16;
    desc.cta_end[3] = desc.cta_end[2] + (W3.N + 15) / 16;
    if (M <= 8)       k_fp8_multi_mma_splitk8<1><<<desc.cta_end[3], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 16) k_fp8_multi_mma_splitk8<2><<<desc.cta_end[3], 256, 0, stream>>>(desc, X, M, K);
    else if (M <= 32) k_fp8_multi_mma_splitk8<4><<<desc.cta_end[3], 256, 0, stream>>>(desc, X, M, K);
    else              k_fp8_multi_mma_splitk8<8><<<desc.cta_end[3], 256, 0, stream>>>(desc, X, M, K);
    return true;
}

void lm_head_f32(cublasHandle_t cublas,
                 const DenseMat& lm_head, const __nv_bfloat16* X, float* logits,
                 int M, __nv_bfloat16* dequant_scratch, cudaStream_t stream) {
    if (M <= 0) return;
    if (lm_head.dtype == DenseDType::BF16) {
        bf16_linear_f32out(cublas, lm_head.bf16, X, logits, M, lm_head.N, lm_head.K, stream);
        return;
    }
    if (lm_head.dtype == DenseDType::NVFP4) {
        if (M <= 64 && (lm_head.K % 64 == 0)) {
            dispatch_nvfp4_smallm<false, true>(lm_head, X, logits, M, stream);
            return;
        }
        constexpr int kChunkN = 4096;
        const float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasSetStream(cublas, stream));
        for (int n0 = 0; n0 < lm_head.N; n0 += kChunkN) {
            int nr = std::min(kChunkN, lm_head.N - n0);
            size_t total_blk = (size_t)nr * (lm_head.K >> 4);
            k_dequant_nvfp4_to_bf16<<<(int)((total_blk + 255) / 256), 256, 0, stream>>>(
                lm_head.nvfp4_codes  + (size_t)n0 * (lm_head.K >> 1),
                lm_head.nvfp4_scales + (size_t)n0 * (lm_head.K >> 4),
                lm_head.row_scale    + n0,
                dequant_scratch, nr, lm_head.K);
            CUBLAS_CHECK(cublasGemmEx(
                cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                nr, M, lm_head.K,
                &alpha,
                dequant_scratch, CUDA_R_16BF, lm_head.K,
                X, CUDA_R_16BF, lm_head.K,
                &beta,
                logits + n0, CUDA_R_32F, lm_head.N,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        return;
    }
    if (M <= 64) {
        dispatch_fp8_smallm<false, true>(lm_head.fp8, lm_head.row_scale, X, logits, M, lm_head.N, lm_head.K, dequant_scratch, stream);
        return;
    }
    // Tile vocab rows in chunks of 4096 into 16 MiB scratch
    constexpr int kChunkN = 4096;
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasSetStream(cublas, stream));
    for (int n0 = 0; n0 < lm_head.N; n0 += kChunkN) {
        int nr = std::min(kChunkN, lm_head.N - n0);
        size_t total_u4 = (size_t)nr * (lm_head.K >> 4);
        k_dequant_fp8_to_bf16<<<(int)((total_u4 + 255) / 256), 256, 0, stream>>>(
            lm_head.fp8 + (size_t)n0 * lm_head.K,
            lm_head.row_scale + n0,
            dequant_scratch, nr, lm_head.K);
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            nr, M, lm_head.K,
            &alpha,
            dequant_scratch, CUDA_R_16BF, lm_head.K,
            X, CUDA_R_16BF, lm_head.K,
            &beta,
            logits + n0, CUDA_R_32F, lm_head.N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
}

// Static-CUDA-Graph-safe GPU presence / frequency / repetition penalty application in-place on [B * blk, V] logits!
// Zero-cost fast exit (< 1 us) when presence==0 && frequency==0 && repetition==1.0.
// Supports speculative verify blocks (blk = 4, 6, 8) by also counting preceding draft tokens verify_ids[b*blk + 1..k]!
__global__ void k_apply_penalties_batch_f32(float* __restrict__ logits,
                                            const int32_t* __restrict__ verify_ids,
                                            const BatchStepMeta* __restrict__ meta,
                                            int blk, int V) {
    const int row = blockIdx.x;
    const int b   = row / blk;
    const int k   = row % blk;
    const float pp = meta->presence_penalty[b];
    const float fp = meta->frequency_penalty[b];
    const float rp = meta->repetition_penalty[b];
    const int n_dry = (k == 0) ? meta->dry_count[b] : 0;
    if (pp == 0.0f && fp == 0.0f && rp == 1.0f && n_dry == 0) return;

    float* row_logits = logits + (size_t)row * V;
    const bool has_pfr = (pp != 0.0f || fp != 0.0f || rp != 1.0f);

    if (has_pfr) {
        const int n_pen = meta->pen_count[b];
        const int32_t* pids   = meta->pen_ids[b];
        const int32_t* pfreqs = meta->pen_freqs[b];

        // Collect unique preceding draft tokens [1..k] for speculative row k > 0
        __shared__ int32_t sm_dtok[kDfBlock];
        __shared__ int32_t sm_dcnt[kDfBlock];
        __shared__ int32_t sm_dfound[kDfBlock];
        __shared__ int32_t sm_nd;

        if (threadIdx.x == 0) {
            int nd = 0;
            if (verify_ids && k > 0) {
                const int32_t* vbase = verify_ids + b * blk;
                const bool use_tree = (meta->is_tree != 0);
                const uint16_t amask = use_tree ? meta->tree_anc_mask[b][k] : 0u;
                for (int d = 1; d <= k; ++d) {
                    if (use_tree && ((amask & (uint16_t)(1u << d)) == 0u)) continue;
                    int32_t tok = vbase[d];
                    if (tok < 0 || tok >= V) continue;
                    int found = -1;
                    for (int u = 0; u < nd; ++u) {
                        if (sm_dtok[u] == tok) { found = u; break; }
                    }
                    if (found >= 0) {
                        sm_dcnt[found] += 1;
                    } else if (nd < kDfBlock) {
                        sm_dtok[nd]   = tok;
                        sm_dcnt[nd]   = 1;
                        sm_dfound[nd] = 0;
                        ++nd;
                    }
                }
            }
            sm_nd = nd;
        }
        __syncthreads();

        const int nd = sm_nd;
        if (pids && pfreqs && n_pen > 0) {
            for (int i = threadIdx.x; i < n_pen; i += blockDim.x) {
                const int32_t tid = __ldg(pids + i);
                if (tid < 0 || tid >= V) continue;
                const int32_t raw_cnt = __ldg(pfreqs + i);
                int32_t comp_cnt = (raw_cnt > 0) ? raw_cnt : 0;
                bool seen_any = (raw_cnt != 0);
                for (int u = 0; u < nd; ++u) {
                    if (sm_dtok[u] == tid) {
                        comp_cnt += sm_dcnt[u];
                        seen_any = true;
                        sm_dfound[u] = 1;
                        break;
                    }
                }
                float l = row_logits[tid];
                if (rp != 1.0f && seen_any) {
                    l = (l > 0.0f) ? (l / rp) : (l * rp);
                }
                if (comp_cnt > 0) {
                    l -= pp + fp * (float)comp_cnt;
                }
                row_logits[tid] = l;
            }
        }
        __syncthreads();

        // Apply penalty to draft tokens that were not yet in committed pen_ids
        if (threadIdx.x < nd && sm_dfound[threadIdx.x] == 0) {
            const int32_t tid      = sm_dtok[threadIdx.x];
            const int32_t comp_cnt = sm_dcnt[threadIdx.x];
            float l = row_logits[tid];
            if (rp != 1.0f) {
                l = (l > 0.0f) ? (l / rp) : (l * rp);
            }
            if (comp_cnt > 0) {
                l -= pp + fp * (float)comp_cnt;
            }
            row_logits[tid] = l;
        }
        __syncthreads();
    }

    // Exact GPU DRY (Don't Repeat Yourself) sequence penalty on root row k==0
    if (n_dry > 0 && meta->dry_ids[b] && meta->dry_penalties[b]) {
        const int32_t* dids  = meta->dry_ids[b];
        const float*   dpens = meta->dry_penalties[b];
        for (int i = threadIdx.x; i < n_dry; i += blockDim.x) {
            const int32_t tid = __ldg(dids + i);
            if (tid >= 0 && tid < V) {
                row_logits[tid] -= __ldg(dpens + i);
            }
        }
    }
}

void gpu_apply_penalties_batch_f32(float* logits,
                                   const int32_t* verify_ids,
                                   const BatchStepMeta* d_meta,
                                   int B, int blk, int V,
                                   cudaStream_t stream) {
    const int M = B * blk;
    if (M <= 0 || !d_meta) return;
    k_apply_penalties_batch_f32<<<M, 256, 0, stream>>>(logits, verify_ids, d_meta, blk, V);
}

static __device__ float   g_argmax_v[28];
static __device__ int32_t g_argmax_i[28];

__global__ void k_argmax_m1_stage1(const float* __restrict__ logits, int V) {
    const int bid = blockIdx.x; // 0..27 (2 CTAs/SM on 14-SM Thor!)
    const int tx  = threadIdx.x;
    const int n4  = V >> 2;
    const int stride = gridDim.x * blockDim.x;
    const float4* x4 = reinterpret_cast<const float4*>(logits);
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    auto consider = [&](float v, int32_t idx) {
        if (v > best_v || (v == best_v && idx < best_i)) { best_v = v; best_i = idx; }
    };
    for (int i = bid * blockDim.x + tx; i < n4; i += stride) {
        float4 f = x4[i];
        int base = i << 2;
        consider(f.x, base + 0);
        consider(f.y, base + 1);
        consider(f.z, base + 2);
        consider(f.w, base + 3);
    }
    if (bid == 0) {
        int tail_i = (n4 << 2) + tx;
        if (tail_i < V) consider(logits[tail_i], tail_i);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float sv[8];
    __shared__ int32_t si[8];
    int lane = tx & 31, wid = tx >> 5;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? sv[lane] : -FLT_MAX;
        best_i = (lane < 8) ? si[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) { g_argmax_v[bid] = best_v; g_argmax_i[bid] = best_i; }
    }
}

__global__ void k_argmax_m1_stage2(int32_t* __restrict__ out_ids) {
    int lane = threadIdx.x;
    float best_v = (lane < 28) ? g_argmax_v[lane] : -FLT_MAX;
    int32_t best_i = (lane < 28) ? g_argmax_i[lane] : 0;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) out_ids[0] = best_i;
}

void argmax_rows_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    if (M == 1 && V >= 4096) {
        k_argmax_m1_stage1<<<28, 256, 0, stream>>>(logits, V);
        k_argmax_m1_stage2<<<1, 32, 0, stream>>>(out_ids);
        return;
    }
    k_argmax_rows_f32<<<M, 256, 0, stream>>>(logits, out_ids, V);
}

void gpu_spec_verify_sample_batch(const float* logits,
                                  const int32_t* verify_ids,
                                  const BatchStepMeta* d_meta,
                                  VerifyResult* out_res,
                                  void* scratch_buf,
                                  int B, int blk, int V,
                                  cudaStream_t stream) {
    const int M = B * blk;
    if (M <= 0) return;
    const int n_splits = (V + 8191) / 8192;
    auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    uint32_t* part_ord = reinterpret_cast<uint32_t*>(base + off); off += align256_sz((size_t)M * n_splits * kMaxSampleTopK * sizeof(uint32_t));
    int32_t*  part_id  = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)M * n_splits * kMaxSampleTopK * sizeof(int32_t));
    int32_t*  topk_ids = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)M * kMaxSampleTopK * sizeof(int32_t));
    float*    topk_val = reinterpret_cast<float*>(base + off);

    k_topk_radix_stage1<<<dim3(n_splits, M), 512, 0, stream>>>(logits, part_ord, part_id, V, kMaxSampleTopK, d_meta);
    k_topk_radix_stage2<<<M, 256, 0, stream>>>(part_ord, part_id, topk_ids, topk_val, n_splits, kMaxSampleTopK, kMaxSampleTopK, d_meta);
    k_spec_verify_sample_batch<<<B, 32, 0, stream>>>(topk_ids, topk_val, verify_ids, d_meta, out_res, blk);
}

void gpu_sample_rows_batch(const float* logits,
                           const BatchStepMeta* d_meta,
                           int32_t* out_ids,
                           void* scratch_buf,
                           int B, int V,
                           cudaStream_t stream) {
    if (B <= 0) return;
    const int n_splits = (V + 8191) / 8192;
    auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    uint32_t* part_ord = reinterpret_cast<uint32_t*>(base + off); off += align256_sz((size_t)B * n_splits * kMaxSampleTopK * sizeof(uint32_t));
    int32_t*  part_id  = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)B * n_splits * kMaxSampleTopK * sizeof(int32_t));
    int32_t*  topk_ids = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)B * kMaxSampleTopK * sizeof(int32_t));
    float*    topk_val = reinterpret_cast<float*>(base + off);

    k_topk_radix_stage1<<<dim3(n_splits, B), 512, 0, stream>>>(logits, part_ord, part_id, V, kMaxSampleTopK, d_meta);
    k_topk_radix_stage2<<<B, 256, 0, stream>>>(part_ord, part_id, topk_ids, topk_val, n_splits, kMaxSampleTopK, kMaxSampleTopK, d_meta);
    k_sample_rows_batch<<<B, 32, 0, stream>>>(topk_ids, topk_val, d_meta, out_ids);
}

void gpu_sample_tree_rows_batch(const float* logits,
                                const BatchStepMeta* d_meta,
                                int32_t* out_ids,
                                void* scratch_buf,
                                int B, int N, int V,
                                cudaStream_t stream) {
    const int M = B * N;
    if (M <= 0) return;
    const int n_splits = (V + 8191) / 8192;
    auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    uint32_t* part_ord = reinterpret_cast<uint32_t*>(base + off); off += align256_sz((size_t)M * n_splits * kMaxSampleTopK * sizeof(uint32_t));
    int32_t*  part_id  = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)M * n_splits * kMaxSampleTopK * sizeof(int32_t));
    int32_t*  topk_ids = reinterpret_cast<int32_t*>(base + off);  off += align256_sz((size_t)M * kMaxSampleTopK * sizeof(int32_t));
    float*    topk_val = reinterpret_cast<float*>(base + off);

    k_topk_radix_stage1<<<dim3(n_splits, M), 512, 0, stream>>>(logits, part_ord, part_id, V, kMaxSampleTopK, d_meta);
    k_topk_radix_stage2<<<M, 256, 0, stream>>>(part_ord, part_id, topk_ids, topk_val, n_splits, kMaxSampleTopK, kMaxSampleTopK, d_meta);
    k_sample_tree_rows_batch<<<M, 32, 0, stream>>>(topk_ids, topk_val, d_meta, out_ids, N);
}

void gpu_topk_radix_rows_f32(const float* logits,
                             int32_t* out_ids,
                             float* out_vals,
                             void* scratch_buf,
                             int M, int V, int K,
                             cudaStream_t stream) {
    if (M <= 0 || K <= 0) return;
    const int n_splits = (V + 8191) / 8192;
    auto align256_sz = [](size_t x) { return (x + 255ull) & ~255ull; };
    uint8_t* base = static_cast<uint8_t*>(scratch_buf);
    size_t off = 0;
    uint32_t* part_ord = reinterpret_cast<uint32_t*>(base + off); off += align256_sz((size_t)M * n_splits * kMaxSampleTopK * sizeof(uint32_t));
    int32_t*  part_id  = reinterpret_cast<int32_t*>(base + off);

    k_topk_radix_stage1<<<dim3(n_splits, M), 512, 0, stream>>>(logits, part_ord, part_id, V, K, nullptr);
    k_topk_radix_stage2<<<M, 256, 0, stream>>>(part_ord, part_id, out_ids, out_vals, n_splits, K, K, nullptr);
}

void topk_rows_f32(const float* logits,
                   int32_t* out_ids, float* out_vals,
                   float* tmp_vals, int32_t* tmp_ids,
                   int M, int V, int K, cudaStream_t stream) {
    if (V >= 2048 && (V & 3) == 0 && K <= 16) {
        k_topk_stage1_fast<<<dim3(kFastTopKBlocks, M), 32, 0, stream>>>(logits, tmp_vals, tmp_ids, V, K);
        k_topk_stage2_128<<<M, 128, 0, stream>>>(tmp_vals, tmp_ids, out_ids, out_vals, K);
        return;
    }
    dim3 g1(kTopKBlocks, M);
    if (V <= kTopKBlocks * 512 * 8 && (V & 3) == 0) {
        k_topk_stage1_f4<<<g1, 512, 0, stream>>>(logits, tmp_vals, tmp_ids, V, K);
    } else {
        k_topk_stage1<<<g1, 256, 0, stream>>>(logits, tmp_vals, tmp_ids, V, K);
    }
    k_topk_stage2<<<M, 64, 0, stream>>>(tmp_vals, tmp_ids, out_ids, out_vals, K);
}

void embed_lookup_bf16(const __nv_bfloat16* embed_table, const int32_t* token_ids,
                       __nv_bfloat16* out, int T, bool expand_hc4, cudaStream_t stream) {
    k_embed_lookup<<<T, 256, 0, stream>>>(embed_table, token_ids, out, T, expand_hc4);
}

void rmsnorm_plain_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w,
                        __nv_bfloat16* out, int T, int D, cudaStream_t stream) {
    if (D == kHidden) {
        k_rmsnorm_plain_2048_u4<false><<<T, 256, 0, stream>>>(nullptr, x, w, out);
    } else {
        k_rmsnorm_plain<false><<<T, 256, 0, stream>>>(nullptr, x, w, out, D);
    }
}

void add_rmsnorm_plain_bf16(__nv_bfloat16* residual, const __nv_bfloat16* x,
                            const __nv_bfloat16* w, __nv_bfloat16* out,
                            int T, int D, cudaStream_t stream) {
    if (D == kHidden) {
        k_rmsnorm_plain_2048_u4<true><<<T, 256, 0, stream>>>(residual, x, w, out);
    } else {
        k_rmsnorm_plain<true><<<T, 256, 0, stream>>>(residual, x, w, out, D);
    }
}

} // namespace pico
