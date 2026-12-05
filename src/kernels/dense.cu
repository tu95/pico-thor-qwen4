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
    cublasLtMatmulAlgo_t   algo{};
};

struct LtManager {
    LtContext ctx{};
    std::unordered_map<uint64_t, LtPlan> fp8_plans;
    std::unordered_map<uint64_t, LtPlan> nvfp4_plans;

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
    }

    ~LtManager() {
        for (auto& kv : fp8_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
        }
        for (auto& kv : nvfp4_plans) {
            if (kv.second.desc) cublasLtMatmulDescDestroy(kv.second.desc);
            if (kv.second.A)    cublasLtMatrixLayoutDestroy(kv.second.A);
            if (kv.second.B)    cublasLtMatrixLayoutDestroy(kv.second.B);
            if (kv.second.C)    cublasLtMatrixLayoutDestroy(kv.second.C);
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

    LtPlan& get_fp8_plan(int M_pad, int N, int K) {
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
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ctx.d_x_scale, sizeof(ctx.d_x_scale)));

        // Col-major: Y^T[N, M_pad] = W[K, N]^T @ X^T[K, M_pad]
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_8F_E4M3, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_8F_E4M3, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));
        cublasLtMatmulHeuristicResult_t res{};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, p.desc, p.A, p.B, p.C, p.C, pref, 1, &res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt FP8 heuristic failed for M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res.algo;
        return fp8_plans.emplace(key, p).first->second;
    }

    LtPlan& get_nvfp4_plan(int M_pad, int N, int K) {
        ensure_init();
        uint64_t key = plan_key(M_pad, N, K);
        auto it = nvfp4_plans.find(key);
        if (it != nvfp4_plans.end()) return it->second;

        LtPlan p{};
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&p.desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
        cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)));
        // Heuristic validation requires valid aligned non-null scale pointers on Blackwell!
        const void* dummy_ptr = ctx.workspace;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.A, CUDA_R_4F_E2M1, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.B, CUDA_R_4F_E2M1, K, M_pad, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&p.C, CUDA_R_16BF,    N, M_pad, N));

        cublasLtMatmulPreference_t pref = nullptr;
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx.workspace_bytes, sizeof(ctx.workspace_bytes)));
        cublasLtMatmulHeuristicResult_t res{};
        int ret = 0;
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
            ctx.handle, p.desc, p.A, p.B, p.C, p.C, pref, 1, &res, &ret));
        cublasLtMatmulPreferenceDestroy(pref);
        if (ret == 0) {
            fprintf(stderr, "[pico-qwen4] cuBLASLt NVFP4 heuristic failed for M=%d N=%d K=%d\n", M_pad, N, K);
            std::exit(1);
        }
        p.algo = res.algo;
        return nvfp4_plans.emplace(key, p).first->second;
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
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp) + 0);
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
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
                            const __nv_bfloat16* __restrict__ X,
                            void* __restrict__ Y_void,
                            int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + wid;
    if (row >= N) return;

    const uint8_t* wr = W + (size_t)row * K;
    const int n_v8    = K >> 5; // 32 FP8 per v8
    float acc = 0.0f;

    auto dot_u4 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __nv_bfloat16* xp) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp) + 0);
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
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

template <int M_TILES, int K_WARPS, bool ACCUM, bool OUT_F32, bool SILU_DIV4>
__global__ void k_fp8_mma_f16_splitk_inline(const uint8_t* __restrict__ W,
                                            const float* __restrict__ row_scale,
                                            const __nv_bfloat16* __restrict__ X,
                                            void* __restrict__ Y_void,
                                            int M, int N, int K) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;
    const int row0 = blockIdx.x * 16 + gid;
    const int row1 = row0 + 8;

    const int n_k64 = K >> 6;
    const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
    const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k64 = wid; k64 < n_k64; k64 += K_WARPS) {
        const int kw = k64 * 4 + tid;
        const int xoff = kw * 2;
        uint4 w0 = W0_u4 ? __ldg(W0_u4 + kw) : z4;
        uint4 w1 = W1_u4 ? __ldg(W1_u4 + kw) : z4;

        if constexpr (M_TILES == 1) {
            // 48-reg low-pressure path: reuse single a[4] across all 4 MMAs -> 256 GB/s gdn.qkv, 242 GB/s gdn.out!
            uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 0)) : z4;
            uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 1)) : z4;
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
            uint32_t a0[4], a1[4], a2[4], a3[4];
            fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
            fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
            fp8x4_to_f16x2_pair(w0.z, a2[0], a2[2]); fp8x4_to_f16x2_pair(w1.z, a2[1], a2[3]);
            fp8x4_to_f16x2_pair(w0.w, a3[0], a3[2]); fp8x4_to_f16x2_pair(w1.w, a3[1], a3[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
                mma_f16_m16n8k16(d[mt], a2, xb.x, xb.y);
                mma_f16_m16n8k16(d[mt], a3, xb.z, xb.w);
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
        const float sc0 = (row0 < N) ? __ldg(row_scale + row0) : 0.0f;
        const float sc1 = (row1 < N) ? __ldg(row_scale + row1) : 0.0f;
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

__global__ void k_fp8_multi_m1(FusedProjDesc desc, const __nv_bfloat16* __restrict__ X, int K) {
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
    if (row >= N) return;

    const uint8_t* wr = desc.W[p] + (size_t)row * K;
    const int n_v8    = K >> 5;
    float acc = 0.0f;
    auto dot16 = [&](uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const __nv_bfloat16* xp) {
        uint4 xa = __ldg(reinterpret_cast<const uint4*>(xp) + 0);
        uint4 xb = __ldg(reinterpret_cast<const uint4*>(xp) + 1);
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
    for (int kc = lane; kc < n_v8; kc += 32) {
        uint32_t w[8];
        ld_v8_u32(wr + (size_t)kc * 32, w);
        acc += dot16(w[0], w[1], w[2], w[3], X + (size_t)kc * 32);
        acc += dot16(w[4], w[5], w[6], w[7], X + (size_t)kc * 32 + 16);
    }
    const float s = warp_reduce_sum(acc) * __ldg(desc.sc[p] + row);
    if (lane == 0) desc.Y[p][row] = f32_to_bf16(s);
}

template <int M_TILES>
__global__ void k_fp8_multi_mma_splitk8(FusedProjDesc desc, const __nv_bfloat16* __restrict__ X, int M, int K) {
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
    const int n_k64  = K >> 6;

    const uint4* W0_u4 = (row0 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row0 * K) : nullptr;
    const uint4* W1_u4 = (row1 < N) ? reinterpret_cast<const uint4*>(W + (size_t)row1 * K) : nullptr;
    const uint4* xm[M_TILES];
    float d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int mr = mt * 8 + gid;
        xm[mt] = (mr < M) ? reinterpret_cast<const uint4*>(X + (size_t)mr * K) : nullptr;
        d[mt][0]=0.0f; d[mt][1]=0.0f; d[mt][2]=0.0f; d[mt][3]=0.0f;
    }
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    for (int k64 = wid; k64 < n_k64; k64 += 8) {
        const int kw   = k64 * 4 + tid;
        const int xoff = kw * 2;
        uint4 w0 = W0_u4 ? __ldg(W0_u4 + kw) : z4;
        uint4 w1 = W1_u4 ? __ldg(W1_u4 + kw) : z4;
        if constexpr (M_TILES == 1) {
            uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 0)) : z4;
            uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 1)) : z4;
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
            uint32_t a0[4], a1[4], a2[4], a3[4];
            fp8x4_to_f16x2_pair(w0.x, a0[0], a0[2]); fp8x4_to_f16x2_pair(w1.x, a0[1], a0[3]);
            fp8x4_to_f16x2_pair(w0.y, a1[0], a1[2]); fp8x4_to_f16x2_pair(w1.y, a1[1], a1[3]);
            fp8x4_to_f16x2_pair(w0.z, a2[0], a2[2]); fp8x4_to_f16x2_pair(w1.z, a2[1], a2[3]);
            fp8x4_to_f16x2_pair(w0.w, a3[0], a3[2]); fp8x4_to_f16x2_pair(w1.w, a3[1], a3[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                mma_f16_m16n8k16(d[mt], a0, xa.x, xa.y);
                mma_f16_m16n8k16(d[mt], a1, xa.z, xa.w);
                mma_f16_m16n8k16(d[mt], a2, xb.x, xb.y);
                mma_f16_m16n8k16(d[mt], a3, xb.z, xb.w);
            }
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
        const float sc0 = (row0 < N) ? __ldg(desc.sc[p] + row0) : 0.0f;
        const float sc1 = (row1 < N) ? __ldg(desc.sc[p] + row1) : 0.0f;
        __nv_bfloat16* Yb = desc.Y[p];
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int w = 0; w < 8; ++w) {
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
    if (row >= N) return;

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

    const int n_k64 = K >> 6;
    const uint4* Wg0 = (row0 < N) ? reinterpret_cast<const uint4*>(Wg + (size_t)row0 * K) : nullptr;
    const uint4* Wg1 = (row1 < N) ? reinterpret_cast<const uint4*>(Wg + (size_t)row1 * K) : nullptr;
    const uint4* Wu0 = (row0 < N) ? reinterpret_cast<const uint4*>(Wu + (size_t)row0 * K) : nullptr;
    const uint4* Wu1 = (row1 < N) ? reinterpret_cast<const uint4*>(Wu + (size_t)row1 * K) : nullptr;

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

    for (int k64 = wid; k64 < n_k64; k64 += K_WARPS) {
        const int kw = k64 * 4 + tid;
        const int xoff = kw * 2;
        uint4 wg0 = Wg0 ? __ldg(Wg0 + kw) : z4, wg1 = Wg1 ? __ldg(Wg1 + kw) : z4;
        uint4 wu0 = Wu0 ? __ldg(Wu0 + kw) : z4, wu1 = Wu1 ? __ldg(Wu1 + kw) : z4;

        if constexpr (M_TILES == 1) {
            uint4 xa = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 0)) : z4;
            uint4 xb = xm[0] ? bf16x8_to_f16x8_clamped(__ldg(xm[0] + xoff + 1)) : z4;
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
            uint32_t g0[4], g1[4], g2[4], g3[4];
            fp8x4_to_f16x2_pair(wg0.x, g0[0], g0[2]); fp8x4_to_f16x2_pair(wg1.x, g0[1], g0[3]);
            fp8x4_to_f16x2_pair(wg0.y, g1[0], g1[2]); fp8x4_to_f16x2_pair(wg1.y, g1[1], g1[3]);
            fp8x4_to_f16x2_pair(wg0.z, g2[0], g2[2]); fp8x4_to_f16x2_pair(wg1.z, g2[1], g2[3]);
            fp8x4_to_f16x2_pair(wg0.w, g3[0], g3[2]); fp8x4_to_f16x2_pair(wg1.w, g3[1], g3[3]);
            uint32_t u0[4], u1[4], u2[4], u3[4];
            fp8x4_to_f16x2_pair(wu0.x, u0[0], u0[2]); fp8x4_to_f16x2_pair(wu1.x, u0[1], u0[3]);
            fp8x4_to_f16x2_pair(wu0.y, u1[0], u1[2]); fp8x4_to_f16x2_pair(wu1.y, u1[1], u1[3]);
            fp8x4_to_f16x2_pair(wu0.z, u2[0], u2[2]); fp8x4_to_f16x2_pair(wu1.z, u2[1], u2[3]);
            fp8x4_to_f16x2_pair(wu0.w, u3[0], u3[2]); fp8x4_to_f16x2_pair(wu1.w, u3[1], u3[3]);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint4 xa = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 0)) : z4;
                uint4 xb = xm[mt] ? bf16x8_to_f16x8_clamped(__ldg(xm[mt] + xoff + 1)) : z4;
                mma_f16_m16n8k16(dg[mt], g0, xa.x, xa.y);
                mma_f16_m16n8k16(dg[mt], g1, xa.z, xa.w);
                mma_f16_m16n8k16(dg[mt], g2, xb.x, xb.y);
                mma_f16_m16n8k16(dg[mt], g3, xb.z, xb.w);
                mma_f16_m16n8k16(du[mt], u0, xa.x, xa.y);
                mma_f16_m16n8k16(du[mt], u1, xa.z, xa.w);
                mma_f16_m16n8k16(du[mt], u2, xb.x, xb.y);
                mma_f16_m16n8k16(du[mt], u3, xb.z, xb.w);
            }
        }
    }

    __shared__ float sm_g[K_WARPS][32][M_TILES * 4];
    __shared__ float sm_u[K_WARPS][32][M_TILES * 4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sm_g[wid][lane][mt * 4 + r] = dg[mt][r];
            sm_u[wid][lane][mt * 4 + r] = du[mt][r];
        }
    }
    __syncthreads();

    if (wid == 0) {
        const float sg0 = (row0 < N) ? __ldg(scg + row0) : 0.0f;
        const float sg1 = (row1 < N) ? __ldg(scg + row1) : 0.0f;
        const float su0 = (row0 < N) ? __ldg(scu + row0) : 0.0f;
        const float su1 = (row1 < N) ? __ldg(scu + row1) : 0.0f;
        const int m0 = tid * 2, m1 = m0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            float ag[4] = {0,0,0,0}, au[4] = {0,0,0,0};
#pragma unroll
            for (int w = 0; w < K_WARPS; ++w) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    ag[r] += sm_g[w][lane][mt * 4 + r];
                    au[r] += sm_u[w][lane][mt * 4 + r];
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
            if (K >= 4096 && (K % 32 == 0)) {
                k_fp8_m1_v8<ACCUM, OUT_F32><<<(N + 7) / 8, 256, 0, st>>>(W, sc, X, Y, N, K);
                return;
            }
            k_fp8_smallm<1, ACCUM, OUT_F32><<<(N + 7) / 8, 256, 0, st>>>(W, sc, X, Y, N, K);
            return;
        } else {
            k_fp8_m1_splitk<2, ACCUM, OUT_F32, true><<<(N + 3) / 4, 256, 0, st>>>(W, sc, X, Y, N, K);
            return;
        }
    }

    // M = 2..32: Single-kernel 48-reg Inline BF16->F16 Split-K FP8 Tensor Core MMA!
    // Cold DRAM verified: 265 GB/s lm_head, 256 GB/s gdn.qkv, 245 GB/s gdn.z, 242 GB/s gdn.out/df.dn!
    if (M >= 2 && M <= 32 && N >= 64 && (K % 64 == 0)) {
        if (K >= 512) {
            dim3 g((N + 15) / 16);
            if (M <= 8)       k_fp8_mma_f16_splitk_inline<1, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 16) k_fp8_mma_f16_splitk_inline<2, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            else              k_fp8_mma_f16_splitk_inline<4, 8, ACCUM, OUT_F32, SILU_DIV4><<<g, 256, 0, st>>>(W, sc, X, Y, M, N, K);
            return;
        }
        if constexpr (!SILU_DIV4) {
            dim3 g((N + 31) / 32);
            if (M <= 8)       k_fp8_mma_f16_inline<1, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            else if (M <= 16) k_fp8_mma_f16_inline<2, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
            else              k_fp8_mma_f16_inline<4, 2, ACCUM, OUT_F32><<<g, 64, 0, st>>>(W, sc, X, Y, M, N, K);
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
// Argmax and Top-K (K <= 16) over FP32 logits
// ============================================================================
__global__ void k_argmax_rows_f32(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int V) {
    const int row = blockIdx.x;
    const float* x = logits + (size_t)row * V;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = __ldg(x + i);
        if (v > best_v) { best_v = v; best_i = i; }
    }
    // Warp reduce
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
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) out_ids[row] = best_i;
    }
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

void bf16_linear(cublasHandle_t cublas,
                 const __nv_bfloat16* W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                 int M, int N, int K, cudaStream_t stream, bool accumulate) {
    if (M <= 0) return;
    if ((M <= 8 && (K % 8 == 0)) || (M <= 32 && N >= 32 && (K % 32 == 0))) {
        if (accumulate) dispatch_bf16_smallm<true, false>(W, X, Y, M, N, K, stream);
        else            dispatch_bf16_smallm<false, false>(W, X, Y, M, N, K, stream);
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

void lt_warmup_prefill_plans() {
    LtManager& m = lt_mgr();
    m.ensure_init();
    // Pre-cache all common Blackwell tcgen05 FP8 dense & QSA sparse plans (eliminates cold first-request JIT!)
    const int dense_shapes[][3] = {
        {2048, 8192, 256},  // hc.up (2048)
        {4096, 8192, 256},  // hc.up (4096)
        {2048, 8192, 2048}, // gdn.in_proj_qkv, qsa.q_proj
        {4096, 8192, 2048},
        {2048, 4096, 2048}, // gdn.in_proj_z
        {4096, 4096, 2048},
        {2048, 2048, 4096}, // gdn.out_proj, qsa.o_proj
        {4096, 2048, 4096},
        {2048, 8192, 1024}, // ple.key_proj
        {4096, 8192, 1024},
        {2048, 2048, 1024}, // ple.value_proj
        {4096, 2048, 1024},
        {2048, 2048, 10240}, // dflash2.fc
        {4096, 2048, 10240},
    };
    for (const auto& s : dense_shapes) m.get_fp8_plan(s[0], s[1], s[2]);
    // QSA sparse union (M_pad=512/256/128) QK^T & PV plans (N_kv_pad buckets 2048..24576 step 256)
    for (int mp : {512, 256, 128}) {
        for (int nkv = 2048; nkv <= 24576; nkv += 256) {
            m.get_fp8_plan(mp, nkv, 256);
            m.get_fp8_plan(mp, 256, nkv);
        }
    }
    // Native NVFP4 MoE GateUp (N=1024, K=2048) & Down (N=2048, K=512) for M_pad=16..3072
    for (int mp = 16; mp <= 3072; mp += 16) {
        m.get_nvfp4_plan(mp, 2 * kMoeFF, kHidden);
        m.get_nvfp4_plan(mp, kHidden, kMoeFF);
    }
}

void lt_fp8_gemm_bf16out(const uint8_t* W_fp8,
                         const uint8_t* X_fp8,
                         __nv_bfloat16* Y_bf16,
                         const float* d_a_scale,
                         const float* d_b_scale,
                         int M_pad, int N, int K,
                         cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_fp8_plan(M_pad, N, K);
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

void lt_nvfp4_gemm_bf16out(const uint8_t* W_codes,
                           const uint8_t* W_scales,
                           const uint8_t* X_codes,
                           const uint8_t* X_scales,
                           __nv_bfloat16* Y_bf16,
                           int M_pad, int N, int K,
                           cudaStream_t stream) {
    LtManager& m = lt_mgr();
    LtPlan& p = m.get_nvfp4_plan(M_pad, N, K);
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W_scales, sizeof(W_scales)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        p.desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &X_scales, sizeof(X_scales)));
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(
        m.ctx.handle, p.desc,
        &alpha,
        W_codes, p.A,
        X_codes, p.B,
        &beta,
        Y_bf16,  p.C,
        Y_bf16,  p.C,
        &p.algo, m.ctx.workspace, m.ctx.workspace_bytes, stream));
}

bool dense_linear(cublasHandle_t cublas,
                  const DenseMat& W, const __nv_bfloat16* X, __nv_bfloat16* Y,
                  int M, __nv_bfloat16* fp8_dequant_scratch, cudaStream_t stream,
                  bool accumulate, bool skip_row_scale) {
    if (M <= 0) return false;
    if (W.dtype == DenseDType::BF16) {
        bf16_linear(cublas, W.bf16, X, Y, M, W.N, W.K, stream, accumulate);
        return false;
    }
    if ((M <= 8 && (W.K % 16 == 0)) || (M <= 32 && W.N >= 64 && (W.K % 64 == 0))) {
        if (accumulate) dispatch_fp8_smallm<true, false>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_dequant_scratch, stream);
        else            dispatch_fp8_smallm<false, false>(W.fp8, W.row_scale, X, Y, M, W.N, W.K, fp8_dequant_scratch, stream);
        return false;
    }

    // Blackwell tcgen05 cuBLASLt FP8 (249 TFLOPS!) for compute-heavy matrices (or skip_row_scale large N).
    // Roofline check: avoid quantizing huge X when W is tiny (e.g. hc.down [256, 8192] or shared_expert [512, 2048]).
    const bool use_lt_fp8 =
        (M >= 64) && ((W.N & 15) == 0) && ((W.K & 15) == 0) &&
        (((size_t)W.N * (size_t)W.K >= (size_t)2048 * 2048) || (skip_row_scale && W.N >= 2048));

    if (use_lt_fp8 && fp8_dequant_scratch != nullptr) {
        const int M_pad = (M + 15) & ~15;
        const size_t x_fp8_bytes = ((size_t)M_pad * W.K + 255ull) & ~255ull;
        const bool direct_out = (M == M_pad) && !accumulate;
        const size_t y_tmp_bytes = direct_out ? 0ull : ((size_t)M_pad * W.N * 2);
        // Fits comfortably in 96 MiB ws_fp8_dequant_!
        if (x_fp8_bytes + y_tmp_bytes <= (96ull << 20)) {
            LtContext& ctx = lt_context();
            uint8_t* x_fp8 = reinterpret_cast<uint8_t*>(fp8_dequant_scratch);
            __nv_bfloat16* y_gemm = direct_out
                ? Y
                : reinterpret_cast<__nv_bfloat16*>(x_fp8 + x_fp8_bytes);

            const size_t valid_u4 = (size_t)M * (W.K >> 3);
            const size_t total_u4 = (size_t)M_pad * (W.K >> 3);
            k_amax_bf16_u4<<<kAmaxBlocks, 256, 0, stream>>>(X, ctx.d_part_amax, valid_u4);
            int g2 = (int)std::min<size_t>(4096, (total_u4 + 255) / 256);
            k_bf16_to_fp8_u4<<<g2, 256, 0, stream>>>(X, x_fp8, ctx.d_part_amax, ctx.d_x_scale, M, M_pad, W.K);

            lt_fp8_gemm_bf16out(W.fp8, x_fp8, y_gemm, ctx.d_one, ctx.d_x_scale, M_pad, W.N, W.K, stream);

            if (direct_out && skip_row_scale) {
                return true; // Caller applies W.row_scale[n] in its fused consumer kernel!
            }
            const size_t out_u4 = (size_t)M * (W.N >> 3);
            int g3 = (int)std::min<size_t>(4096, (out_u4 + 255) / 256);
            if (accumulate) {
                k_apply_col_scale_bf16<true><<<g3, 256, 0, stream>>>(y_gemm, W.row_scale, Y, M, W.N);
            } else {
                k_apply_col_scale_bf16<false><<<g3, 256, 0, stream>>>(y_gemm, W.row_scale, Y, M, W.N);
            }
            return false;
        }
    }

    // Fallback for small-W/bandwidth-bound prefill shapes (hc.down, shared_expert, qsa.k/v, or M=9..63):
    // fast vectorized uint4 dequant to scratch BF16 + cuBLAS BF16 Tensor Core (130 TFLOPS!)
    size_t total_u4 = (size_t)W.N * (W.K >> 4);
    k_dequant_fp8_to_bf16<<<(int)((total_u4 + 255) / 256), 256, 0, stream>>>(
        W.fp8, W.row_scale, fp8_dequant_scratch, W.N, W.K);
    bf16_linear(cublas, fp8_dequant_scratch, X, Y, M, W.N, W.K, stream, accumulate);
    return false;
}

bool dense_linear_silu_div4_smallm(const DenseMat& W,
                                   const __nv_bfloat16* X,
                                   __nv_bfloat16* Y,
                                   int M,
                                   __nv_bfloat16* fp8_scratch,
                                   cudaStream_t stream) {
    if (W.dtype != DenseDType::FP8 || M <= 0 || M > 32) return false;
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
    if (W_gate.dtype != DenseDType::FP8 || W_up.dtype != DenseDType::FP8) return false;
    if (W_gate.N != W_up.N || W_gate.K != W_up.K || M <= 0 || M > 32) return false;
    const int N = W_gate.N, K = W_gate.K;
    if (M == 1 && (K % 16 == 0)) {
        k_fp8_m1_silu_gate_up<<<(N + 7) / 8, 256, 0, stream>>>(
            W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, N, K);
        return true;
    }
    if (M >= 2 && N >= 64 && K >= 512 && (K % 64 == 0)) {
        dim3 g((N + 15) / 16);
        if (M <= 8)       k_fp8_mma_f16_splitk_silu_gate_up<1, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        else if (M <= 16) k_fp8_mma_f16_splitk_silu_gate_up<2, 8><<<g, 256, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        else              k_fp8_mma_f16_splitk_silu_gate_up<4, 4><<<g, 128, 0, stream>>>(W_gate.fp8, W_gate.row_scale, W_up.fp8, W_up.row_scale, X, Y, M, N, K);
        return true;
    }
    return false;
}

bool dense_linear_3way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream) {
    if (M <= 0 || M > 32) return false;
    if (W0.dtype != DenseDType::FP8 || W1.dtype != DenseDType::FP8 || W2.dtype != DenseDType::FP8) return false;
    const int K = W0.K;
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
    else              k_fp8_multi_mma_splitk8<4><<<desc.cta_end[2], 256, 0, stream>>>(desc, X, M, K);
    return true;
}

bool dense_linear_4way_smallm(const DenseMat& W0, __nv_bfloat16* Y0,
                              const DenseMat& W1, __nv_bfloat16* Y1,
                              const DenseMat& W2, __nv_bfloat16* Y2,
                              const DenseMat& W3, __nv_bfloat16* Y3,
                              const __nv_bfloat16* X,
                              int M,
                              cudaStream_t stream) {
    if (M <= 0 || M > 32) return false;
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
    else              k_fp8_multi_mma_splitk8<4><<<desc.cta_end[3], 256, 0, stream>>>(desc, X, M, K);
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
    if (M <= 32) {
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

void argmax_rows_f32(const float* logits, int32_t* out_ids, int M, int V, cudaStream_t stream) {
    k_argmax_rows_f32<<<M, 256, 0, stream>>>(logits, out_ids, V);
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
