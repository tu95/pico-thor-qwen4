#include "weights.cuh"
#include "kernels/dense.cuh"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace pico {
namespace {

// Blackwell sm_110a 128x4 NVFP4 scale-factor swizzle on GPU during load (< 0.5 ms/layer, 0 extra VRAM!)
__global__ void k_swizzle_nvfp4_scales(const uint8_t* __restrict__ src,
                                       uint8_t* __restrict__ dst,
                                       int n_exp, int R, int KB) {
    const size_t total = (size_t)n_exp * (size_t)R * (size_t)KB;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int kb = (int)(idx % KB);
    const size_t t = idx / KB;
    const int row = (int)(t % R);
    const int e   = (int)(t / R);
    dst[(size_t)e * (size_t)R * KB + nvfp4_sf_idx(row, kb, KB)] = src[idx];
}

// On-the-fly per-row BF16 -> FP8-E4M3 quantization on GPU (optional --dense-dtype fp8).
__global__ void k_quant_bf16_to_fp8_rowwise(const __nv_bfloat16* __restrict__ src,
                                            uint8_t* __restrict__ dst_fp8,
                                            float* __restrict__ dst_scale,
                                            int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* rsrc = src + (size_t)row * K;
    uint8_t* rdst = dst_fp8 + (size_t)row * K;

    float local_max = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(bf16_to_f32(rsrc[k])));
    }
    // Block reduction for max
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    local_max = warp_reduce_max(local_max);
    if (lane == 0) smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();

    float amax = smem[0];
    float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) dst_scale[row] = scale;

    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        rdst[k] = f32_to_fp8_e4m3(bf16_to_f32(rsrc[k]) * inv_scale);
    }
}

bool pread_all(int fd, void* dst, size_t n, uint64_t off) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        ssize_t r = ::pread(fd, p + done, n - done, (off_t)(off + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

struct FileCache {
    std::vector<int> fds;
    explicit FileCache(const std::vector<std::string>& paths) : fds(paths.size(), -1) {
        for (size_t i = 0; i < paths.size(); ++i) {
            fds[i] = ::open(paths[i].c_str(), O_RDONLY);
        }
    }
    ~FileCache() {
        for (int fd : fds) if (fd >= 0) ::close(fd);
    }
    bool read(const TensorEntry& t, void* dst, std::string& err) const {
        if (t.file_idx < 0 || t.file_idx >= (int)fds.size() || fds[t.file_idx] < 0) {
            err = "file not open for tensor: " + t.name;
            return false;
        }
        if (!pread_all(fds[t.file_idx], dst, t.nbytes, t.file_offset)) {
            err = "pread failed for tensor: " + t.name;
            return false;
        }
        return true;
    }
};

} // namespace

ModelWeights::~ModelWeights() {
    for (void* p : allocs_) {
        if (p) cudaFree(p);
    }
}

void* ModelWeights::alloc_gpu(size_t bytes) {
    if (bytes == 0) return nullptr;
    // Align to 256 bytes
    size_t aligned = (bytes + 255ull) & ~255ull;
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, aligned));
    allocs_.push_back(p);
    vram_bytes_ += aligned;
    return p;
}

bool ModelWeights::load(const std::string& target_dir,
                        const std::string& dflash2_dir,
                        const std::string& lora_dir,
                        DenseDType dense_dtype,
                        std::string& err,
                        bool enable_vision) {
    auto t0 = std::chrono::steady_clock::now();
    dense_dtype_ = dense_dtype;

    SafetensorsRepo repo;
    if (!repo.open(target_dir, err)) return false;
    if (!ple_disk.init(repo, err)) return false;

    FileCache fc(repo.files());

    // Double-buffered 2x32 MiB pinned host bounce + 2x32 MiB GPU staging + async load stream!
    // Keeps exact same 64 MiB host RAM & 64 MiB GPU staging budget while overlapping NVMe pread
    // with H2D DMA + GPU FP8/NVFP4 quantization & 128x4 scale swizzling!
    constexpr size_t kBounceBytes = 32ull << 20;
    uint8_t* h_bounce[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaHostAlloc(&h_bounce[0], kBounceBytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaHostAlloc(&h_bounce[1], kBounceBytes, cudaHostAllocDefault));
    GpuBuf d_stage[2];
    d_stage[0].alloc(kBounceBytes);
    d_stage[1].alloc(kBounceBytes);
    cudaStream_t load_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&load_stream, cudaStreamNonBlocking));
    cudaEvent_t slot_done[2] = {nullptr, nullptr};
    CUDA_CHECK(cudaEventCreateWithFlags(&slot_done[0], cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&slot_done[1], cudaEventDisableTiming));
    bool slot_busy[2] = {false, false};
    int cur_slot = 0;

    auto wait_slot = [&](int s) {
        if (slot_busy[s]) {
            CUDA_CHECK(cudaEventSynchronize(slot_done[s]));
            slot_busy[s] = false;
        }
    };
    auto mark_slot = [&](int s) {
        CUDA_CHECK(cudaEventRecord(slot_done[s], load_stream));
        slot_busy[s] = true;
    };

    auto cleanup = [&]() {
        if (load_stream) {
            cudaStreamSynchronize(load_stream);
            cudaStreamDestroy(load_stream);
            load_stream = nullptr;
        }
        for (int s = 0; s < 2; ++s) {
            if (slot_done[s]) { cudaEventDestroy(slot_done[s]); slot_done[s] = nullptr; }
            if (h_bounce[s])  { cudaFreeHost(h_bounce[s]);      h_bounce[s] = nullptr; }
        }
    };

    // Helper: stream a BF16 tensor of arbitrary size asynchronously into GPU using double-buffered h_bounce
    auto copy_bf16_to_gpu_fc = [&](const FileCache& fcache, const TensorEntry& t, __nv_bfloat16* d_dst) -> bool {
        if (t.dtype != DType::BF16) {
            err = "expected BF16 for " + t.name;
            return false;
        }
        uint64_t rem = t.nbytes;
        uint64_t off = 0;
        while (rem > 0) {
            size_t chunk = (size_t)std::min<uint64_t>(rem, kBounceBytes);
            int s = cur_slot;
            cur_slot ^= 1;
            wait_slot(s);
            if (!pread_all(fcache.fds[t.file_idx], h_bounce[s], chunk, t.file_offset + off)) {
                err = "pread failed for " + t.name;
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<uint8_t*>(d_dst) + off, h_bounce[s], chunk,
                                       cudaMemcpyHostToDevice, load_stream));
            mark_slot(s);
            off += chunk;
            rem -= chunk;
        }
        return true;
    };

    auto load_bf16_raw = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
        const TensorEntry& t = repo.require(name);
        if ((size_t)t.numel() != expected_elems || t.dtype != DType::BF16) {
            err = "shape/dtype mismatch for " + name;
            return nullptr;
        }
        auto* p = static_cast<__nv_bfloat16*>(alloc_gpu(t.nbytes));
        if (!copy_bf16_to_gpu_fc(fc, t, p)) return nullptr;
        return p;
    };

    auto load_f32_vec = [&](const std::string& name, size_t expected_elems) -> float* {
        const TensorEntry& t = repo.require(name);
        if ((size_t)t.numel() != expected_elems) {
            err = "numel mismatch for " + name;
            return nullptr;
        }
        std::vector<float> hv;
        if (!repo.read_tensor_f32(t, hv, err)) return nullptr;
        auto* p = static_cast<float*>(alloc_gpu(expected_elems * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(p, hv.data(), expected_elems * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };

    auto load_dense = [&](const SafetensorsRepo& r, const FileCache& fcache,
                          const std::string& name, int N, int K, DenseMat& out, bool allow_fp8) -> bool {
        const TensorEntry& t = r.require(name);
        if (t.dtype != DType::BF16 || (int64_t)t.numel() != (int64_t)N * K) {
            err = "dense shape/dtype mismatch for " + name;
            return false;
        }
        out.N = N;
        out.K = K;
        if (!allow_fp8 || dense_dtype_ == DenseDType::BF16) {
            out.dtype = DenseDType::BF16;
            out.bf16 = static_cast<__nv_bfloat16*>(alloc_gpu((size_t)N * K * 2));
            return copy_bf16_to_gpu_fc(fcache, t, out.bf16);
        } else {
            out.dtype = DenseDType::FP8;
            out.fp8 = static_cast<uint8_t*>(alloc_gpu((size_t)N * K));
            out.row_scale = static_cast<float*>(alloc_gpu((size_t)N * sizeof(float)));
            // Stream row chunks asynchronously through double-buffered d_stage[0..1] and quantize rowwise on GPU
            int max_rows = std::max(1, (int)(kBounceBytes / ((size_t)K * 2)));
            for (int r0 = 0; r0 < N; r0 += max_rows) {
                int nr = std::min(max_rows, N - r0);
                size_t nbytes = (size_t)nr * K * 2;
                int s = cur_slot;
                cur_slot ^= 1;
                wait_slot(s);
                if (!pread_all(fcache.fds[t.file_idx], h_bounce[s], nbytes,
                               t.file_offset + (uint64_t)r0 * K * 2)) {
                    err = "pread failed for " + name;
                    return false;
                }
                CUDA_CHECK(cudaMemcpyAsync(d_stage[s].ptr, h_bounce[s], nbytes, cudaMemcpyHostToDevice, load_stream));
                k_quant_bf16_to_fp8_rowwise<<<nr, 256, 0, load_stream>>>(
                    d_stage[s].as<__nv_bfloat16>(),
                    out.fp8 + (size_t)r0 * K,
                    out.row_scale + r0,
                    nr, K);
                mark_slot(s);
            }
        }
        return true;
    };

    auto load_dense_nvfp4 = [&](const SafetensorsRepo& r, const FileCache& fcache,
                                const std::string& name, int N, int K, DenseMat& out) -> bool {
        const TensorEntry& t = r.require(name);
        if (t.dtype != DType::BF16 || (int64_t)t.numel() != (int64_t)N * K || (K & 15) != 0) {
            err = "nvfp4 dense shape/dtype mismatch for " + name;
            return false;
        }
        out.N = N;
        out.K = K;
        out.dtype = DenseDType::NVFP4;
        out.nvfp4_codes  = static_cast<uint8_t*>(alloc_gpu((size_t)N * (K >> 1)));
        out.nvfp4_scales = static_cast<uint8_t*>(alloc_gpu((size_t)N * (K >> 4)));
        out.row_scale    = static_cast<float*>(alloc_gpu((size_t)N * sizeof(float)));
        int max_rows = std::max(1, (int)(kBounceBytes / ((size_t)K * 2)));
        for (int r0 = 0; r0 < N; r0 += max_rows) {
            int nr = std::min(max_rows, N - r0);
            size_t nbytes = (size_t)nr * K * 2;
            int s = cur_slot;
            cur_slot ^= 1;
            wait_slot(s);
            if (!pread_all(fcache.fds[t.file_idx], h_bounce[s], nbytes,
                           t.file_offset + (uint64_t)r0 * K * 2)) {
                err = "pread failed for " + name;
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(d_stage[s].ptr, h_bounce[s], nbytes, cudaMemcpyHostToDevice, load_stream));
            nvfp4_quantize_bf16_rowwise(
                d_stage[s].as<__nv_bfloat16>(),
                out.nvfp4_codes  + (size_t)r0 * (K >> 1),
                out.nvfp4_scales + (size_t)r0 * (K >> 4),
                out.row_scale    + r0,
                nr, K, load_stream);
            mark_slot(s);
        }
        return true;
    };

    try {
        const std::string mp = "model.language_model.";

        fprintf(stderr, "[pico-qwen4] Loading embed_tokens, lm_head, hyper_connection_mixer...\n");
        embed_tokens = load_bf16_raw(mp + "embed_tokens.weight", (size_t)kVocab * kHidden);
        if (!embed_tokens) { cleanup(); return false; }

        if (!load_dense(repo, fc, "lm_head.weight", kVocab, kHidden, lm_head, true)) {
            cleanup(); return false;
        }

        final_hc.hc_norm = load_bf16_raw(mp + "hyper_connection_mixer.hc_norm.weight", kHCDim);
        if (!final_hc.hc_norm) { cleanup(); return false; }
        if (!load_dense(repo, fc, mp + "hyper_connection_mixer.input_mix_weight_down.weight", kHCRank, kHCDim, final_hc.down, true)) {
            cleanup(); return false;
        }
        if (!load_dense(repo, fc, mp + "hyper_connection_mixer.input_mix_weight_up.weight", kHCDim, kHCRank, final_hc.up, true)) {
            cleanup(); return false;
        }

        auto load_hc = [&](const std::string& pfx, HC4Weights& h) -> bool {
            h.hc_norm = load_bf16_raw(pfx + "hc_norm.weight", kHCDim);
            h.block_inject = load_bf16_raw(pfx + "block_inject_weight.weight", (size_t)kHC * kHCDim);
            if (!h.hc_norm || !h.block_inject) return false;
            if (!load_dense(repo, fc, pfx + "input_mix_weight_down.weight", kHCRank, kHCDim, h.down, true)) return false;
            if (!load_dense(repo, fc, pfx + "input_mix_weight_up.weight", kHCDim, kHCRank, h.up, true)) return false;
            return true;
        };

        // Load all 40 layers
        std::vector<float> h_s2(kExperts);
        for (int l = 0; l < kLayers; ++l) {
            LayerWeights& lw = layers[l];
            lw.is_qsa = is_qsa_layer(l);
            lw.has_ple = (l == kPleLayer);
            const std::string lp = mp + "layers." + std::to_string(l) + ".";

            if (!load_hc(lp + "attn_hyper_connection.", lw.attn_hc)) { cleanup(); return false; }
            if (!load_hc(lp + "mlp_hyper_connection.", lw.mlp_hc))   { cleanup(); return false; }

            if (lw.has_ple) {
                const std::string pp = lp + "ple.";
                if (!load_dense(repo, fc, pp + "key_proj.weight", kHCDim, kPleEmbedDim, lw.ple.key_proj, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, pp + "value_proj.weight", kHidden, kPleEmbedDim, lw.ple.value_proj, true)) { cleanup(); return false; }
                lw.ple.norm_key   = load_bf16_raw(pp + "norm_key.weight", kHCDim);
                lw.ple.norm_query = load_bf16_raw(pp + "norm_query.weight", kHCDim);
                lw.ple.norm_conv  = load_bf16_raw(pp + "norm_conv.weight", kHCDim);
                lw.ple.conv1d     = load_bf16_raw(pp + "conv1d.weight", (size_t)kHCDim * kPleConvK);
                if (!lw.ple.norm_key || !lw.ple.norm_query || !lw.ple.norm_conv || !lw.ple.conv1d) {
                    cleanup(); return false;
                }
            }

            if (!lw.is_qsa) {
                const std::string gp = lp + "linear_attn.";
                if (!load_dense(repo, fc, gp + "in_proj_qkv.weight", kGdnQKVDim, kHidden, lw.gdn.in_proj_qkv, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, gp + "in_proj_z.weight",   kGdnVDim,   kHidden, lw.gdn.in_proj_z,   true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, gp + "out_proj.weight",    kHidden,    kGdnVDim, lw.gdn.out_proj,   true)) { cleanup(); return false; }
                lw.gdn.in_proj_a = load_bf16_raw(gp + "in_proj_a.weight", (size_t)kGdnVHeads * kHidden);
                lw.gdn.in_proj_b = load_bf16_raw(gp + "in_proj_b.weight", (size_t)kGdnVHeads * kHidden);
                lw.gdn.conv1d    = load_bf16_raw(gp + "conv1d.weight",    (size_t)kGdnQKVDim * kGdnConvK);
                lw.gdn.norm      = load_bf16_raw(gp + "norm.weight",      kGdnHeadDim);
                lw.gdn.A_log     = load_f32_vec(gp + "A_log",             kGdnVHeads);
                lw.gdn.dt_bias   = load_f32_vec(gp + "dt_bias",           kGdnVHeads);
                if (!lw.gdn.in_proj_a || !lw.gdn.in_proj_b || !lw.gdn.conv1d ||
                    !lw.gdn.norm || !lw.gdn.A_log || !lw.gdn.dt_bias) {
                    cleanup(); return false;
                }
            } else {
                const std::string qp = lp + "self_attn.";
                if (!load_dense(repo, fc, qp + "q_proj.weight", kQsaQGateDim, kHidden, lw.qsa.q_proj, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, qp + "k_proj.weight", kQsaKVDim,    kHidden, lw.qsa.k_proj, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, qp + "v_proj.weight", kQsaKVDim,    kHidden, lw.qsa.v_proj, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, qp + "o_proj.weight", kHidden,      kQsaQDim, lw.qsa.o_proj, true)) { cleanup(); return false; }
                if (!load_dense(repo, fc, qp + "indexer.index_qk_proj.weight", kIdxProjDim, kHidden, lw.qsa.idx_qk_proj, true)) { cleanup(); return false; }
                lw.qsa.q_norm     = load_bf16_raw(qp + "q_norm.weight", kQsaHeadDim);
                lw.qsa.k_norm     = load_bf16_raw(qp + "k_norm.weight", kQsaHeadDim);
                lw.qsa.idx_q_norm = load_bf16_raw(qp + "indexer.q_layernorm.weight", kIdxHeadDim);
                lw.qsa.idx_k_norm = load_bf16_raw(qp + "indexer.k_layernorm.weight", kIdxHeadDim);
                if (!lw.qsa.q_norm || !lw.qsa.k_norm || !lw.qsa.idx_q_norm || !lw.qsa.idx_k_norm) {
                    cleanup(); return false;
                }
            }

            // MoE Router + Shared Expert
            lw.moe.router_gate        = load_bf16_raw(lp + "mlp.gate.weight", (size_t)kExperts * kHidden);
            lw.moe.shared_expert_gate = load_bf16_raw(lp + "mlp.shared_expert_gate.weight", kHidden);
            if (!lw.moe.router_gate || !lw.moe.shared_expert_gate) { cleanup(); return false; }
            if (!load_dense(repo, fc, lp + "mlp.shared_expert.gate_proj.weight", kSharedFF, kHidden, lw.moe.shared_gate, true)) { cleanup(); return false; }
            if (!load_dense(repo, fc, lp + "mlp.shared_expert.up_proj.weight",   kSharedFF, kHidden, lw.moe.shared_up,   true)) { cleanup(); return false; }
            if (!load_dense(repo, fc, lp + "mlp.shared_expert.down_proj.weight", kHidden, kSharedFF, lw.moe.shared_down, true)) { cleanup(); return false; }

            // 256 Routed NVFP4 Experts -> Blackwell sm_110a fused GateUp + 128x4 swizzled scales (ZERO extra VRAM!)
            constexpr size_t kGateCodeBytes  = (size_t)kMoeFF * (kHidden / 2);  // 524,288 B
            constexpr size_t kGateScaleBytes = (size_t)kMoeFF * (kHidden / 16); //  65,536 B
            constexpr size_t kDownCodeBytes  = (size_t)kHidden * (kMoeFF / 2);  // 524,288 B
            constexpr size_t kDownScaleBytes = (size_t)kHidden * (kMoeFF / 16); //  65,536 B
            lw.moe.gate_up_codes  = static_cast<uint8_t*>(alloc_gpu((size_t)kExperts * 2 * kGateCodeBytes));
            lw.moe.gate_up_scales = static_cast<uint8_t*>(alloc_gpu((size_t)kExperts * 2 * kGateScaleBytes));
            lw.moe.down_codes     = static_cast<uint8_t*>(alloc_gpu((size_t)kExperts * kDownCodeBytes));
            lw.moe.down_scales    = static_cast<uint8_t*>(alloc_gpu((size_t)kExperts * kDownScaleBytes));
            lw.moe.gate_s2        = static_cast<float*>(alloc_gpu((size_t)kExperts * sizeof(float)));
            lw.moe.up_s2          = static_cast<float*>(alloc_gpu((size_t)kExperts * sizeof(float)));
            lw.moe.down_s2        = static_cast<float*>(alloc_gpu((size_t)kExperts * sizeof(float)));

            // Load fused gate+up [256, 1024, 1024] + swizzled scales [256, 1024, 128] (OpenMP parallel pread + async double-buffer!)
            {
                constexpr int kBatchGU = 16; // 16 * (1 MiB + 128 KiB) = 18 MiB <= 32 MiB bounce slot
                const size_t gu_w_bytes = 2 * kGateCodeBytes;
                const size_t gu_s_bytes = 2 * kGateScaleBytes;
                std::vector<float> h_gs2(kExperts), h_us2(kExperts);
                struct GuEntry {
                    const TensorEntry *gw, *gs, *g2, *uw, *us, *u2;
                };
                GuEntry jobs[kBatchGU];

                for (int e0 = 0; e0 < kExperts; e0 += kBatchGU) {
                    int ne = std::min(kBatchGU, kExperts - e0);
                    for (int i = 0; i < ne; ++i) {
                        int e = e0 + i;
                        std::string gp = lp + "mlp.experts." + std::to_string(e) + ".gate_proj.";
                        std::string up = lp + "mlp.experts." + std::to_string(e) + ".up_proj.";
                        jobs[i].gw = &repo.require(gp + "weight");
                        jobs[i].gs = &repo.require(gp + "weight_scale");
                        jobs[i].g2 = &repo.require(gp + "weight_scale_2");
                        jobs[i].uw = &repo.require(up + "weight");
                        jobs[i].us = &repo.require(up + "weight_scale");
                        jobs[i].u2 = &repo.require(up + "weight_scale_2");
                        if (jobs[i].gw->nbytes != kGateCodeBytes || jobs[i].gs->nbytes != kGateScaleBytes || jobs[i].g2->nbytes != 4 ||
                            jobs[i].uw->nbytes != kGateCodeBytes || jobs[i].us->nbytes != kGateScaleBytes || jobs[i].u2->nbytes != 4) {
                            err = "NVFP4 gate/up shape mismatch at " + gp;
                            cleanup(); return false;
                        }
                    }
                    int s = cur_slot;
                    cur_slot ^= 1;
                    wait_slot(s);
                    uint8_t* h_w_base = h_bounce[s];
                    uint8_t* h_s_base = h_bounce[s] + (size_t)kBatchGU * gu_w_bytes;
                    std::atomic<bool> io_ok{true};
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(8)
#endif
                    for (int i = 0; i < ne; ++i) {
                        if (!io_ok.load(std::memory_order_relaxed)) continue;
                        int e = e0 + i;
                        std::string local_err;
                        if (!fc.read(*jobs[i].gw, h_w_base + (size_t)i * gu_w_bytes, local_err) ||
                            !fc.read(*jobs[i].uw, h_w_base + (size_t)i * gu_w_bytes + kGateCodeBytes, local_err) ||
                            !fc.read(*jobs[i].gs, h_s_base + (size_t)i * gu_s_bytes, local_err) ||
                            !fc.read(*jobs[i].us, h_s_base + (size_t)i * gu_s_bytes + kGateScaleBytes, local_err) ||
                            !fc.read(*jobs[i].g2, &h_gs2[e], local_err) ||
                            !fc.read(*jobs[i].u2, &h_us2[e], local_err)) {
                            io_ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    if (!io_ok.load()) {
                        err = "NVFP4 gate/up pread failed at layer " + std::to_string(l);
                        cleanup(); return false;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(lw.moe.gate_up_codes + (size_t)e0 * gu_w_bytes,
                                               h_w_base, (size_t)ne * gu_w_bytes, cudaMemcpyHostToDevice, load_stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_stage[s].ptr, h_s_base, (size_t)ne * gu_s_bytes,
                                               cudaMemcpyHostToDevice, load_stream));
                    size_t total_s = (size_t)ne * (2 * kMoeFF) * (kHidden / 16);
                    k_swizzle_nvfp4_scales<<<(int)((total_s + 255) / 256), 256, 0, load_stream>>>(
                        d_stage[s].as<uint8_t>(),
                        lw.moe.gate_up_scales + (size_t)e0 * gu_s_bytes,
                        ne, 2 * kMoeFF, kHidden / 16);
                    mark_slot(s);
                }
                CUDA_CHECK(cudaMemcpy(lw.moe.gate_s2, h_gs2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lw.moe.up_s2,   h_us2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
            }

            // Load down [256, 2048, 256] + swizzled scales [256, 2048, 32] (OpenMP parallel pread + async double-buffer!)
            {
                constexpr int kBatchD = 32; // 32 * (512 KiB + 64 KiB) = 18 MiB <= 32 MiB bounce slot
                struct DnEntry {
                    const TensorEntry *w, *s, *s2;
                };
                DnEntry jobs[kBatchD];

                for (int e0 = 0; e0 < kExperts; e0 += kBatchD) {
                    int ne = std::min(kBatchD, kExperts - e0);
                    for (int i = 0; i < ne; ++i) {
                        int e = e0 + i;
                        std::string dp = lp + "mlp.experts." + std::to_string(e) + ".down_proj.";
                        jobs[i].w  = &repo.require(dp + "weight");
                        jobs[i].s  = &repo.require(dp + "weight_scale");
                        jobs[i].s2 = &repo.require(dp + "weight_scale_2");
                        if (jobs[i].w->nbytes != kDownCodeBytes || jobs[i].s->nbytes != kDownScaleBytes || jobs[i].s2->nbytes != 4) {
                            err = "NVFP4 down shape mismatch at " + dp;
                            cleanup(); return false;
                        }
                    }
                    int s = cur_slot;
                    cur_slot ^= 1;
                    wait_slot(s);
                    uint8_t* h_w_base = h_bounce[s];
                    uint8_t* h_s_base = h_bounce[s] + (size_t)kBatchD * kDownCodeBytes;
                    std::atomic<bool> io_ok{true};
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(8)
#endif
                    for (int i = 0; i < ne; ++i) {
                        if (!io_ok.load(std::memory_order_relaxed)) continue;
                        int e = e0 + i;
                        std::string local_err;
                        if (!fc.read(*jobs[i].w,  h_w_base + (size_t)i * kDownCodeBytes, local_err) ||
                            !fc.read(*jobs[i].s,  h_s_base + (size_t)i * kDownScaleBytes, local_err) ||
                            !fc.read(*jobs[i].s2, &h_s2[e], local_err)) {
                            io_ok.store(false, std::memory_order_relaxed);
                        }
                    }
                    if (!io_ok.load()) {
                        err = "NVFP4 down pread failed at layer " + std::to_string(l);
                        cleanup(); return false;
                    }
                    CUDA_CHECK(cudaMemcpyAsync(lw.moe.down_codes + (size_t)e0 * kDownCodeBytes,
                                               h_w_base, (size_t)ne * kDownCodeBytes, cudaMemcpyHostToDevice, load_stream));
                    CUDA_CHECK(cudaMemcpyAsync(d_stage[s].ptr, h_s_base, (size_t)ne * kDownScaleBytes,
                                               cudaMemcpyHostToDevice, load_stream));
                    size_t total_s = (size_t)ne * kHidden * (kMoeFF / 16);
                    k_swizzle_nvfp4_scales<<<(int)((total_s + 255) / 256), 256, 0, load_stream>>>(
                        d_stage[s].as<uint8_t>(),
                        lw.moe.down_scales + (size_t)e0 * kDownScaleBytes,
                        ne, kHidden, kMoeFF / 16);
                    mark_slot(s);
                }
                CUDA_CHECK(cudaMemcpy(lw.moe.down_s2, h_s2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
            }

            if ((l + 1) % 10 == 0 || l == 0) {
                fprintf(stderr, "[pico-qwen4] Loaded layer %2d/%d (VRAM %.2f GiB)\n",
                        l + 1, kLayers, (double)vram_bytes_ / (double)(1ull << 30));
            }
        }

        // Load optional native Qwen4-VL Vision Encoder (333 BF16 tensors = 851.8 MiB, 100% lossless BF16!)
        const char* vis_env = std::getenv("PICO_ENABLE_VISION");
        const bool vis_allow = enable_vision && !(vis_env && std::strcmp(vis_env, "0") == 0);
        if (vis_allow && repo.find("model.visual.patch_embed.proj.weight") != nullptr) {
            const size_t vram_before_vis = vram_bytes_;
            fprintf(stderr, "[pico-qwen4] Loading native Qwen4-VL Vision Encoder (27L ViT + 2x2 Merger, BF16)...\n");
            vision.patch_proj_w = load_bf16_raw("model.visual.patch_embed.proj.weight", (size_t)kVisHidden * kVisPatchDim);
            vision.patch_proj_b = load_bf16_raw("model.visual.patch_embed.proj.bias",   (size_t)kVisHidden);
            vision.pos_embed    = load_bf16_raw("model.visual.pos_embed.weight",        (size_t)kVisPosEmbedCount * kVisHidden);
            if (!vision.patch_proj_w || !vision.patch_proj_b || !vision.pos_embed) {
                cleanup(); return false;
            }
            for (int l = 0; l < kVisDepth; ++l) {
                VisionBlockWeights& vb = vision.blocks[l];
                std::string vp = "model.visual.blocks." + std::to_string(l) + ".";
                vb.norm1_w = load_bf16_raw(vp + "norm1.weight",         (size_t)kVisHidden);
                vb.norm1_b = load_bf16_raw(vp + "norm1.bias",           (size_t)kVisHidden);
                vb.norm2_w = load_bf16_raw(vp + "norm2.weight",         (size_t)kVisHidden);
                vb.norm2_b = load_bf16_raw(vp + "norm2.bias",           (size_t)kVisHidden);
                vb.qkv_w   = load_bf16_raw(vp + "attn.qkv.weight",      (size_t)3 * kVisHidden * kVisHidden);
                vb.qkv_b   = load_bf16_raw(vp + "attn.qkv.bias",        (size_t)3 * kVisHidden);
                vb.proj_w  = load_bf16_raw(vp + "attn.proj.weight",     (size_t)kVisHidden * kVisHidden);
                vb.proj_b  = load_bf16_raw(vp + "attn.proj.bias",       (size_t)kVisHidden);
                vb.fc1_w   = load_bf16_raw(vp + "mlp.linear_fc1.weight",(size_t)kVisIntermediate * kVisHidden);
                vb.fc1_b   = load_bf16_raw(vp + "mlp.linear_fc1.bias",  (size_t)kVisIntermediate);
                vb.fc2_w   = load_bf16_raw(vp + "mlp.linear_fc2.weight",(size_t)kVisHidden * kVisIntermediate);
                vb.fc2_b   = load_bf16_raw(vp + "mlp.linear_fc2.bias",  (size_t)kVisHidden);
                if (!vb.norm1_w || !vb.norm1_b || !vb.norm2_w || !vb.norm2_b ||
                    !vb.qkv_w || !vb.qkv_b || !vb.proj_w || !vb.proj_b ||
                    !vb.fc1_w || !vb.fc1_b || !vb.fc2_w || !vb.fc2_b) {
                    cleanup(); return false;
                }
            }
            vision.merger_norm_w = load_bf16_raw("model.visual.merger.norm.weight",       (size_t)kVisHidden);
            vision.merger_norm_b = load_bf16_raw("model.visual.merger.norm.bias",         (size_t)kVisHidden);
            vision.merger_fc1_w  = load_bf16_raw("model.visual.merger.linear_fc1.weight", (size_t)kVisMergerDim * kVisMergerDim);
            vision.merger_fc1_b  = load_bf16_raw("model.visual.merger.linear_fc1.bias",   (size_t)kVisMergerDim);
            vision.merger_fc2_w  = load_bf16_raw("model.visual.merger.linear_fc2.weight", (size_t)kHidden * kVisMergerDim);
            vision.merger_fc2_b  = load_bf16_raw("model.visual.merger.linear_fc2.bias",   (size_t)kHidden);
            if (!vision.merger_norm_w || !vision.merger_norm_b || !vision.merger_fc1_w ||
                !vision.merger_fc1_b || !vision.merger_fc2_w || !vision.merger_fc2_b) {
                cleanup(); return false;
            }
            vision.loaded = true;
            fprintf(stderr, "[pico-qwen4] Loaded Vision Encoder: 27L ViT + Merger (%.1f MiB BF16 VRAM)\n",
                    (double)(vram_bytes_ - vram_before_vis) / (1024.0 * 1024.0));
        }

        // Load optional DFlash2 drafter directly from its raw BF16 safetensors
        if (!dflash2_dir.empty()) {
            SafetensorsRepo df_repo;
            if (!df_repo.open(dflash2_dir, err)) { cleanup(); return false; }
            FileCache df_fc(df_repo.files());

            auto load_df_bf16 = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
                const TensorEntry& t = df_repo.require(name);
                if ((size_t)t.numel() != expected_elems || t.dtype != DType::BF16) {
                    err = "DFlash2 shape/dtype mismatch for " + name;
                    return nullptr;
                }
                auto* p = static_cast<__nv_bfloat16*>(alloc_gpu(t.nbytes));
                if (!copy_bf16_to_gpu_fc(df_fc, t, p)) return nullptr;
                return p;
            };

            const bool df2_allow_fp8 = (std::getenv("PICO_DF2_BF16") == nullptr);
            // Default PICO_DF2_NVFP4=0 (FP8 drafter + shared FP8 lm_head: higher AL, faster B=4/8, -250 MiB VRAM, zero extra quant!)
            const char* df2_nv4_env  = std::getenv("PICO_DF2_NVFP4");
            const bool df2_use_nvfp4 = (dense_dtype == DenseDType::FP8) && df2_allow_fp8 &&
                                       (df2_nv4_env && df2_nv4_env[0] != '\0' && std::strcmp(df2_nv4_env, "0") != 0);
            const char* lm_nv4_env   = std::getenv("PICO_DF2_LM_HEAD_NVFP4");
            const bool df2_lm_nvfp4  = df2_use_nvfp4 &&
                                       (!lm_nv4_env || std::strcmp(lm_nv4_env, "0") != 0);
            auto load_df_dense = [&](const std::string& name, int N, int K, DenseMat& out) -> bool {
                if (df2_use_nvfp4) return load_dense_nvfp4(df_repo, df_fc, name, N, K, out);
                return load_dense(df_repo, df_fc, name, N, K, out, df2_allow_fp8);
            };
            fprintf(stderr, "[pico-qwen4] Loading DFlash2 drafter (%s, shadow_lm_head=%s) from %s...\n",
                    df2_use_nvfp4 ? "NVFP4" : ((dense_dtype == DenseDType::FP8 && df2_allow_fp8) ? "FP8" : "native BF16"),
                    df2_lm_nvfp4 ? "NVFP4" : "shared",
                    dflash2_dir.c_str());
            if (!load_df_dense("fc.weight", kHidden, kDfNumTaps * kHidden, dflash2.fc)) {
                cleanup(); return false;
            }
            if (df2_lm_nvfp4) {
                if (!load_dense_nvfp4(repo, fc, "lm_head.weight", kVocab, kHidden, dflash2.lm_head_nvfp4)) {
                    cleanup(); return false;
                }
            }
            dflash2.hidden_norm     = load_df_bf16("hidden_norm.weight", kHidden);
            dflash2.norm            = load_df_bf16("norm.weight", kHidden);
            dflash2.sel_hidden_proj = load_df_bf16("candidate_selector.hidden_projection.weight", (size_t)kDfSelRank * kHidden);
            dflash2.sel_pred_cb     = load_df_bf16("candidate_selector.predecessor_codebook", (size_t)kVocab * kDfSelRank);
            dflash2.sel_succ_cb     = load_df_bf16("candidate_selector.successor_codebook",   (size_t)kVocab * kDfSelRank);
            if (!dflash2.hidden_norm || !dflash2.norm || !dflash2.sel_hidden_proj ||
                !dflash2.sel_pred_cb || !dflash2.sel_succ_cb) {
                cleanup(); return false;
            }

            for (int l = 0; l < kDfLayers; ++l) {
                DFlash2LayerWeights& dl = dflash2.layers[l];
                std::string dp = "layers." + std::to_string(l) + ".";
                dl.input_norm     = load_df_bf16(dp + "input_layernorm.weight", kHidden);
                dl.post_attn_norm = load_df_bf16(dp + "post_attention_layernorm.weight", kHidden);
                dl.attn_conv_base = load_df_bf16(dp + "attention_conv.base_kernel", (size_t)2 * kDfConvTaps * kHidden);
                dl.attn_conv_proj = load_df_bf16(dp + "attention_conv.kernel_projection.weight", (size_t)kDfConvProjDim * kHidden);
                dl.mlp_conv_base  = load_df_bf16(dp + "mlp_conv.base_kernel", (size_t)2 * kDfConvTaps * kHidden);
                dl.mlp_conv_proj  = load_df_bf16(dp + "mlp_conv.kernel_projection.weight", (size_t)kDfConvProjDim * kHidden);
                dl.q_norm         = load_df_bf16(dp + "self_attn.q_norm.weight", kDfHeadDim);
                dl.k_norm         = load_df_bf16(dp + "self_attn.k_norm.weight", kDfHeadDim);
                if (!dl.input_norm || !dl.post_attn_norm || !dl.attn_conv_base || !dl.attn_conv_proj ||
                    !dl.mlp_conv_base || !dl.mlp_conv_proj || !dl.q_norm || !dl.k_norm) {
                    cleanup(); return false;
                }
                if (!load_df_dense(dp + "self_attn.q_proj.weight", kDfQDim,  kHidden, dl.q_proj) ||
                    !load_df_dense(dp + "self_attn.k_proj.weight", kDfKVDim, kHidden, dl.k_proj) ||
                    !load_df_dense(dp + "self_attn.v_proj.weight", kDfKVDim, kHidden, dl.v_proj) ||
                    !load_df_dense(dp + "self_attn.o_proj.weight", kHidden,  kDfQDim, dl.o_proj) ||
                    !load_df_dense(dp + "mlp.gate_proj.weight",    kDfFF,    kHidden, dl.gate_proj) ||
                    !load_df_dense(dp + "mlp.up_proj.weight",      kDfFF,    kHidden, dl.up_proj) ||
                    !load_df_dense(dp + "mlp.down_proj.weight",    kHidden,  kDfFF,   dl.down_proj)) {
                    cleanup(); return false;
                }
            }
            dflash2.loaded = true;
        }

        // Load optional orthogonal abliteration LoRA (exact FP32 rank-2 output-space projection: 416 KiB VRAM!)
        if (!lora_dir.empty()) {
            SafetensorsRepo lora_repo;
            if (!lora_repo.open(lora_dir, err)) { cleanup(); return false; }

            ablate_layers_loaded = 0;
            for (int l = 0; l < kLayers; ++l) {
                std::string pfx = "base_model.model.model.language_model.layers." + std::to_string(l) + ".";
                const TensorEntry* t_sh = lora_repo.find(pfx + "mlp.shared_expert.down_proj.lora_B.weight");
                if (!t_sh) {
                    pfx = "model.language_model.layers." + std::to_string(l) + ".";
                    t_sh = lora_repo.find(pfx + "mlp.shared_expert.down_proj.lora_B.weight");
                }
                if (!t_sh) continue;

                if (t_sh->shape.size() != 2 || t_sh->shape[0] != kHidden ||
                    (t_sh->shape[1] != 1 && t_sh->shape[1] != 2)) {
                    err = "unexpected abliteration LoRA shape for " + t_sh->name;
                    cleanup(); return false;
                }
                const int rank = (int)t_sh->shape[1];
                std::vector<float> h_sh;
                if (!lora_repo.read_tensor_f32(*t_sh, h_sh, err)) { cleanup(); return false; }

                // Verify attention residual writer shares the exact same output subspace B!
                const std::string att_name = pfx + (layers[l].is_qsa ? "self_attn.o_proj.lora_B.weight"
                                                                     : "linear_attn.out_proj.lora_B.weight");
                const TensorEntry* t_att = lora_repo.find(att_name);
                if (!t_att) {
                    err = "missing matching attention abliteration LoRA tensor: " + att_name;
                    cleanup(); return false;
                }
                std::vector<float> h_att;
                if (!lora_repo.read_tensor_f32(*t_att, h_att, err)) { cleanup(); return false; }
                if (h_att.size() != h_sh.size()) {
                    err = "attention vs shared_expert LoRA shape mismatch at layer " + std::to_string(l);
                    cleanup(); return false;
                }
                float max_bdiff = 0.0f;
                for (size_t i = 0; i < h_sh.size(); ++i) {
                    max_bdiff = std::max(max_bdiff, std::fabs(h_sh[i] - h_att[i]));
                }
                if (max_bdiff > 1e-3f) {
                    err = "LoRA layer " + std::to_string(l) + " attn/mlp lora_B mismatch (max_diff=" +
                          std::to_string(max_bdiff) + "); only uniform subspace abliteration LoRAs are supported";
                    cleanup(); return false;
                }

                std::vector<float> u0(kHidden, 0.0f), u1(kHidden, 0.0f);
                double ss0 = 0.0, ss1 = 0.0, dot01 = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    double v0 = (double)h_sh[(size_t)d * rank + 0];
                    double v1 = (rank == 2) ? (double)h_sh[(size_t)d * rank + 1] : 0.0;
                    ss0 += v0 * v0;
                    ss1 += v1 * v1;
                    dot01 += v0 * v1;
                }
                double n0 = std::sqrt(ss0);
                double n1 = std::sqrt(ss1);
                if (n0 > 1e-6 && n1 > 1e-6) {
                    double cos01 = std::fabs(dot01 / (n0 * n1));
                    if (cos01 > 1e-2) {
                        err = "LoRA layer " + std::to_string(l) + " rank-2 columns are not orthogonal (|cos|=" +
                              std::to_string(cos01) + ")";
                        cleanup(); return false;
                    }
                }
                for (int d = 0; d < kHidden; ++d) {
                    u0[d] = (n0 > 1e-6) ? (float)(-h_sh[(size_t)d * rank + 0] / n0) : 0.0f;
                    u1[d] = (rank == 2 && n1 > 1e-6) ? (float)(-h_sh[(size_t)d * rank + 1] / n1) : 0.0f;
                }

                auto* d_u0 = static_cast<float*>(alloc_gpu((size_t)kHidden * sizeof(float)));
                auto* d_u1 = static_cast<float*>(alloc_gpu((size_t)kHidden * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_u0, u0.data(), (size_t)kHidden * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_u1, u1.data(), (size_t)kHidden * sizeof(float), cudaMemcpyHostToDevice));

                layers[l].ablate.u0     = d_u0;
                layers[l].ablate.u1     = d_u1;
                layers[l].ablate.alpha0 = (float)n0;
                layers[l].ablate.alpha1 = (float)n1;
                layers[l].has_ablate    = true;
                ++ablate_layers_loaded;
            }
            if (ablate_layers_loaded == 0) {
                err = "no abliteration LoRA layers found in " + lora_dir;
                cleanup(); return false;
            }
            fprintf(stderr, "[pico-qwen4] Loaded abliteration LoRA (exact FP32 rank-2 subspace projection) for %d layers (%.1f KiB VRAM)\n",
                    ablate_layers_loaded, (double)ablate_layers_loaded * 2.0 * kHidden * sizeof(float) / 1024.0);
        }
    } catch (const std::exception& ex) {
        err = ex.what();
        cleanup();
        return false;
    }

    cleanup();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[pico-qwen4] Weights loaded directly from safetensors in %.2fs: %.2f GiB GPU VRAM (dense=%s, dflash2=%s, vision=%s, ablate=%dL)\n",
            sec, (double)vram_bytes_ / (double)(1ull << 30),
            dense_dtype_ == DenseDType::FP8 ? "fp8" : "bf16",
            dflash2.loaded ? "on" : "off",
            vision.loaded ? "on" : "off",
            ablate_layers_loaded);
    return true;
}

} // namespace pico
