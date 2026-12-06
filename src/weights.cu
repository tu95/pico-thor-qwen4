#include "weights.cuh"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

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
                        bool load_vision) {
    auto t0 = std::chrono::steady_clock::now();
    dense_dtype_ = dense_dtype;

    SafetensorsRepo repo;
    if (!repo.open(target_dir, err)) return false;
    if (!ple_disk.init(repo, err)) return false;

    FileCache fc(repo.files());

    // Reusable 64 MiB pinned host bounce buffer + 64 MiB GPU staging buffer for BF16->FP8 / NVFP4 pack
    // Keeps peak host RAM < 90 MiB during the entire 23.4 GiB load!
    constexpr size_t kBounceBytes = 64ull << 20;
    uint8_t* h_bounce = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_bounce, kBounceBytes, cudaHostAllocDefault));
    GpuBuf d_stage_a;
    d_stage_a.alloc(kBounceBytes);

    auto cleanup = [&]() {
        if (h_bounce) cudaFreeHost(h_bounce);
    };

    // Helper: stream a BF16 tensor of arbitrary size directly into a GPU pointer using h_bounce
    auto copy_bf16_to_gpu = [&](const TensorEntry& t, __nv_bfloat16* d_dst) -> bool {
        if (t.dtype != DType::BF16) {
            err = "expected BF16 for " + t.name;
            return false;
        }
        uint64_t rem = t.nbytes;
        uint64_t off = 0;
        while (rem > 0) {
            size_t chunk = (size_t)std::min<uint64_t>(rem, kBounceBytes);
            if (!pread_all(fc.fds[t.file_idx], h_bounce, chunk, t.file_offset + off)) {
                err = "pread failed for " + t.name;
                return false;
            }
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(d_dst) + off, h_bounce, chunk, cudaMemcpyHostToDevice));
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
        if (!copy_bf16_to_gpu(t, p)) return nullptr;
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
            uint64_t rem = t.nbytes, off = 0;
            while (rem > 0) {
                size_t chunk = (size_t)std::min<uint64_t>(rem, kBounceBytes);
                if (!pread_all(fcache.fds[t.file_idx], h_bounce, chunk, t.file_offset + off)) {
                    err = "pread failed for " + name;
                    return false;
                }
                CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(out.bf16) + off, h_bounce, chunk, cudaMemcpyHostToDevice));
                off += chunk;
                rem -= chunk;
            }
        } else {
            out.dtype = DenseDType::FP8;
            out.fp8 = static_cast<uint8_t*>(alloc_gpu((size_t)N * K));
            out.row_scale = static_cast<float*>(alloc_gpu((size_t)N * sizeof(float)));
            // Stream row chunks through d_stage_a and quantize rowwise on GPU
            int max_rows = std::max(1, (int)(kBounceBytes / ((size_t)K * 2)));
            for (int r0 = 0; r0 < N; r0 += max_rows) {
                int nr = std::min(max_rows, N - r0);
                size_t nbytes = (size_t)nr * K * 2;
                if (!pread_all(fcache.fds[t.file_idx], h_bounce, nbytes,
                               t.file_offset + (uint64_t)r0 * K * 2)) {
                    err = "pread failed for " + name;
                    return false;
                }
                CUDA_CHECK(cudaMemcpy(d_stage_a.ptr, h_bounce, nbytes, cudaMemcpyHostToDevice));
                k_quant_bf16_to_fp8_rowwise<<<nr, 256>>>(
                    d_stage_a.as<__nv_bfloat16>(),
                    out.fp8 + (size_t)r0 * K,
                    out.row_scale + r0,
                    nr, K);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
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

            // Load fused gate+up [256, 1024, 1024] + swizzled scales [256, 1024, 128]
            {
                constexpr int kBatchGU = 32; // 32 * (1 MiB + 128 KiB) = 36 MiB <= 64 MiB bounce
                const size_t gu_w_bytes = 2 * kGateCodeBytes;
                const size_t gu_s_bytes = 2 * kGateScaleBytes;
                uint8_t* h_w_base = h_bounce;
                uint8_t* h_s_base = h_bounce + (size_t)kBatchGU * gu_w_bytes;
                std::vector<float> h_gs2(kExperts), h_us2(kExperts);

                for (int e0 = 0; e0 < kExperts; e0 += kBatchGU) {
                    int ne = std::min(kBatchGU, kExperts - e0);
                    for (int i = 0; i < ne; ++i) {
                        int e = e0 + i;
                        std::string gp = lp + "mlp.experts." + std::to_string(e) + ".gate_proj.";
                        std::string up = lp + "mlp.experts." + std::to_string(e) + ".up_proj.";
                        const TensorEntry& tgw = repo.require(gp + "weight");
                        const TensorEntry& tgs = repo.require(gp + "weight_scale");
                        const TensorEntry& tg2 = repo.require(gp + "weight_scale_2");
                        const TensorEntry& tuw = repo.require(up + "weight");
                        const TensorEntry& tus = repo.require(up + "weight_scale");
                        const TensorEntry& tu2 = repo.require(up + "weight_scale_2");
                        if (tgw.nbytes != kGateCodeBytes || tgs.nbytes != kGateScaleBytes || tg2.nbytes != 4 ||
                            tuw.nbytes != kGateCodeBytes || tus.nbytes != kGateScaleBytes || tu2.nbytes != 4) {
                            err = "NVFP4 gate/up shape mismatch at " + gp;
                            cleanup(); return false;
                        }
                        if (!fc.read(tgw, h_w_base + (size_t)i * gu_w_bytes, err) ||
                            !fc.read(tuw, h_w_base + (size_t)i * gu_w_bytes + kGateCodeBytes, err) ||
                            !fc.read(tgs, h_s_base + (size_t)i * gu_s_bytes, err) ||
                            !fc.read(tus, h_s_base + (size_t)i * gu_s_bytes + kGateScaleBytes, err) ||
                            !fc.read(tg2, &h_gs2[e], err) ||
                            !fc.read(tu2, &h_us2[e], err)) {
                            cleanup(); return false;
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(lw.moe.gate_up_codes + (size_t)e0 * gu_w_bytes,
                                          h_w_base, (size_t)ne * gu_w_bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_stage_a.ptr, h_s_base, (size_t)ne * gu_s_bytes, cudaMemcpyHostToDevice));
                    size_t total_s = (size_t)ne * (2 * kMoeFF) * (kHidden / 16);
                    k_swizzle_nvfp4_scales<<<(int)((total_s + 255) / 256), 256>>>(
                        d_stage_a.as<uint8_t>(),
                        lw.moe.gate_up_scales + (size_t)e0 * gu_s_bytes,
                        ne, 2 * kMoeFF, kHidden / 16);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                CUDA_CHECK(cudaMemcpy(lw.moe.gate_s2, h_gs2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(lw.moe.up_s2,   h_us2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
            }

            // Load down [256, 2048, 256] + swizzled scales [256, 2048, 32]
            {
                constexpr int kBatchD = 64; // 64 * (512 KiB + 64 KiB) = 36 MiB <= 64 MiB bounce
                uint8_t* h_w_base = h_bounce;
                uint8_t* h_s_base = h_bounce + (size_t)kBatchD * kDownCodeBytes;
                for (int e0 = 0; e0 < kExperts; e0 += kBatchD) {
                    int ne = std::min(kBatchD, kExperts - e0);
                    for (int i = 0; i < ne; ++i) {
                        int e = e0 + i;
                        std::string dp = lp + "mlp.experts." + std::to_string(e) + ".down_proj.";
                        const TensorEntry& tw = repo.require(dp + "weight");
                        const TensorEntry& ts = repo.require(dp + "weight_scale");
                        const TensorEntry& t2 = repo.require(dp + "weight_scale_2");
                        if (tw.nbytes != kDownCodeBytes || ts.nbytes != kDownScaleBytes || t2.nbytes != 4) {
                            err = "NVFP4 down shape mismatch at " + dp;
                            cleanup(); return false;
                        }
                        if (!fc.read(tw, h_w_base + (size_t)i * kDownCodeBytes, err) ||
                            !fc.read(ts, h_s_base + (size_t)i * kDownScaleBytes, err) ||
                            !fc.read(t2, &h_s2[e], err)) {
                            cleanup(); return false;
                        }
                    }
                    CUDA_CHECK(cudaMemcpy(lw.moe.down_codes + (size_t)e0 * kDownCodeBytes,
                                          h_w_base, (size_t)ne * kDownCodeBytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_stage_a.ptr, h_s_base, (size_t)ne * kDownScaleBytes, cudaMemcpyHostToDevice));
                    size_t total_s = (size_t)ne * kHidden * (kMoeFF / 16);
                    k_swizzle_nvfp4_scales<<<(int)((total_s + 255) / 256), 256>>>(
                        d_stage_a.as<uint8_t>(),
                        lw.moe.down_scales + (size_t)e0 * kDownScaleBytes,
                        ne, kHidden, kMoeFF / 16);
                    CUDA_CHECK(cudaDeviceSynchronize());
                }
                CUDA_CHECK(cudaMemcpy(lw.moe.down_s2, h_s2.data(), (size_t)kExperts * sizeof(float), cudaMemcpyHostToDevice));
            }

            if ((l + 1) % 10 == 0 || l == 0) {
                fprintf(stderr, "[pico-qwen4] Loaded layer %2d/%d (VRAM %.2f GiB)\n",
                        l + 1, kLayers, (double)vram_bytes_ / (double)(1ull << 30));
            }
        }

        // Load optional Vision Encoder (333 BF16 tensors in model.visual.*)
        if (load_vision && repo.find("model.visual.patch_embed.proj.weight") != nullptr) {
            const size_t vram_before = vram_bytes_;
            const std::string vp = "model.visual.";
            vision.patch_proj_w = load_bf16_raw(vp + "patch_embed.proj.weight", (size_t)kVisHidden * kVisPatchDim);
            vision.patch_proj_b = load_bf16_raw(vp + "patch_embed.proj.bias",   kVisHidden);
            vision.pos_embed    = load_bf16_raw(vp + "pos_embed.weight",        (size_t)kVisPosEmbeds * kVisHidden);
            if (!vision.patch_proj_w || !vision.patch_proj_b || !vision.pos_embed) {
                cleanup(); return false;
            }
            for (int i = 0; i < kVisLayers; ++i) {
                VisionBlockWeights& vb = vision.blocks[i];
                const std::string bp = vp + "blocks." + std::to_string(i) + ".";
                vb.norm1_w = load_bf16_raw(bp + "norm1.weight",         kVisHidden);
                vb.norm1_b = load_bf16_raw(bp + "norm1.bias",           kVisHidden);
                vb.norm2_w = load_bf16_raw(bp + "norm2.weight",         kVisHidden);
                vb.norm2_b = load_bf16_raw(bp + "norm2.bias",           kVisHidden);
                vb.qkv_w   = load_bf16_raw(bp + "attn.qkv.weight",      (size_t)3 * kVisHidden * kVisHidden);
                vb.qkv_b   = load_bf16_raw(bp + "attn.qkv.bias",        (size_t)3 * kVisHidden);
                vb.proj_w  = load_bf16_raw(bp + "attn.proj.weight",     (size_t)kVisHidden * kVisHidden);
                vb.proj_b  = load_bf16_raw(bp + "attn.proj.bias",       kVisHidden);
                vb.fc1_w   = load_bf16_raw(bp + "mlp.linear_fc1.weight",(size_t)kVisFF * kVisHidden);
                vb.fc1_b   = load_bf16_raw(bp + "mlp.linear_fc1.bias",  kVisFF);
                vb.fc2_w   = load_bf16_raw(bp + "mlp.linear_fc2.weight",(size_t)kVisHidden * kVisFF);
                vb.fc2_b   = load_bf16_raw(bp + "mlp.linear_fc2.bias",  kVisHidden);
                if (!vb.norm1_w || !vb.norm1_b || !vb.norm2_w || !vb.norm2_b ||
                    !vb.qkv_w || !vb.qkv_b || !vb.proj_w || !vb.proj_b ||
                    !vb.fc1_w || !vb.fc1_b || !vb.fc2_w || !vb.fc2_b) {
                    cleanup(); return false;
                }
            }
            vision.merger_norm_w = load_bf16_raw(vp + "merger.norm.weight",       kVisHidden);
            vision.merger_norm_b = load_bf16_raw(vp + "merger.norm.bias",         kVisHidden);
            vision.merger_fc1_w  = load_bf16_raw(vp + "merger.linear_fc1.weight", (size_t)kVisMergeDim * kVisMergeDim);
            vision.merger_fc1_b  = load_bf16_raw(vp + "merger.linear_fc1.bias",   kVisMergeDim);
            vision.merger_fc2_w  = load_bf16_raw(vp + "merger.linear_fc2.weight", (size_t)kHidden * kVisMergeDim);
            vision.merger_fc2_b  = load_bf16_raw(vp + "merger.linear_fc2.bias",   kHidden);
            if (!vision.merger_norm_w || !vision.merger_norm_b ||
                !vision.merger_fc1_w || !vision.merger_fc1_b ||
                !vision.merger_fc2_w || !vision.merger_fc2_b) {
                cleanup(); return false;
            }
            vision.loaded = true;
            fprintf(stderr, "[pico-qwen4] Loaded Vision Encoder (27L ViT + Merger, %.2f MiB BF16)\n",
                    (double)(vram_bytes_ - vram_before) / (double)(1ull << 20));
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
                uint64_t rem = t.nbytes, off = 0;
                while (rem > 0) {
                    size_t chunk = (size_t)std::min<uint64_t>(rem, kBounceBytes);
                    if (!pread_all(df_fc.fds[t.file_idx], h_bounce, chunk, t.file_offset + off)) {
                        err = "DFlash2 pread failed for " + name;
                        return nullptr;
                    }
                    CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(p) + off, h_bounce, chunk, cudaMemcpyHostToDevice));
                    off += chunk;
                    rem -= chunk;
                }
                return p;
            };

            const bool df2_allow_fp8 = (std::getenv("PICO_DF2_BF16") == nullptr);
            fprintf(stderr, "[pico-qwen4] Loading DFlash2 drafter (%s) from %s...\n",
                    (dense_dtype == DenseDType::FP8 && df2_allow_fp8) ? "FP8" : "native BF16", dflash2_dir.c_str());
            if (!load_dense(df_repo, df_fc, "fc.weight", kHidden, kDfNumTaps * kHidden, dflash2.fc, df2_allow_fp8)) {
                cleanup(); return false;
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
                if (!load_dense(df_repo, df_fc, dp + "self_attn.q_proj.weight", kDfQDim,  kHidden, dl.q_proj, df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "self_attn.k_proj.weight", kDfKVDim, kHidden, dl.k_proj, df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "self_attn.v_proj.weight", kDfKVDim, kHidden, dl.v_proj, df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "self_attn.o_proj.weight", kHidden,  kDfQDim, dl.o_proj, df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "mlp.gate_proj.weight",    kDfFF,    kHidden, dl.gate_proj, df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "mlp.up_proj.weight",      kDfFF,    kHidden, dl.up_proj,   df2_allow_fp8) ||
                    !load_dense(df_repo, df_fc, dp + "mlp.down_proj.weight",    kHidden,  kDfFF,   dl.down_proj, df2_allow_fp8)) {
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

bool ModelWeights::load_vision_only(const std::string& path, std::string& err) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsRepo repo;
    if (!repo.open(path, err)) return false;
    if (repo.find("model.visual.patch_embed.proj.weight") == nullptr) {
        err = "no model.visual.* tensors found in " + path;
        return false;
    }
    FileCache fc(repo.files());
    constexpr size_t kBounceBytes = 64ull << 20;
    uint8_t* h_bounce = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_bounce, kBounceBytes, cudaHostAllocDefault));
    auto cleanup = [&]() { if (h_bounce) cudaFreeHost(h_bounce); };

    auto load_bf16_raw = [&](const std::string& name, size_t expected_elems) -> __nv_bfloat16* {
        const TensorEntry& t = repo.require(name);
        if ((size_t)t.numel() != expected_elems || t.dtype != DType::BF16) {
            err = "shape/dtype mismatch for " + name;
            return nullptr;
        }
        auto* p = static_cast<__nv_bfloat16*>(alloc_gpu(t.nbytes));
        uint64_t rem = t.nbytes, off = 0;
        while (rem > 0) {
            size_t chunk = (size_t)std::min<uint64_t>(rem, kBounceBytes);
            if (!pread_all(fc.fds[t.file_idx], h_bounce, chunk, t.file_offset + off)) {
                err = "pread failed for " + name;
                return nullptr;
            }
            CUDA_CHECK(cudaMemcpy(reinterpret_cast<uint8_t*>(p) + off, h_bounce, chunk, cudaMemcpyHostToDevice));
            off += chunk;
            rem -= chunk;
        }
        return p;
    };

    try {
        const std::string vp = "model.visual.";
        vision.patch_proj_w = load_bf16_raw(vp + "patch_embed.proj.weight", (size_t)kVisHidden * kVisPatchDim);
        vision.patch_proj_b = load_bf16_raw(vp + "patch_embed.proj.bias",   kVisHidden);
        vision.pos_embed    = load_bf16_raw(vp + "pos_embed.weight",        (size_t)kVisPosEmbeds * kVisHidden);
        if (!vision.patch_proj_w || !vision.patch_proj_b || !vision.pos_embed) { cleanup(); return false; }
        for (int i = 0; i < kVisLayers; ++i) {
            VisionBlockWeights& vb = vision.blocks[i];
            const std::string bp = vp + "blocks." + std::to_string(i) + ".";
            vb.norm1_w = load_bf16_raw(bp + "norm1.weight",         kVisHidden);
            vb.norm1_b = load_bf16_raw(bp + "norm1.bias",           kVisHidden);
            vb.norm2_w = load_bf16_raw(bp + "norm2.weight",         kVisHidden);
            vb.norm2_b = load_bf16_raw(bp + "norm2.bias",           kVisHidden);
            vb.qkv_w   = load_bf16_raw(bp + "attn.qkv.weight",      (size_t)3 * kVisHidden * kVisHidden);
            vb.qkv_b   = load_bf16_raw(bp + "attn.qkv.bias",        (size_t)3 * kVisHidden);
            vb.proj_w  = load_bf16_raw(bp + "attn.proj.weight",     (size_t)kVisHidden * kVisHidden);
            vb.proj_b  = load_bf16_raw(bp + "attn.proj.bias",       kVisHidden);
            vb.fc1_w   = load_bf16_raw(bp + "mlp.linear_fc1.weight",(size_t)kVisFF * kVisHidden);
            vb.fc1_b   = load_bf16_raw(bp + "mlp.linear_fc1.bias",  kVisFF);
            vb.fc2_w   = load_bf16_raw(bp + "mlp.linear_fc2.weight",(size_t)kVisHidden * kVisFF);
            vb.fc2_b   = load_bf16_raw(bp + "mlp.linear_fc2.bias",  kVisHidden);
            if (!vb.norm1_w || !vb.norm1_b || !vb.norm2_w || !vb.norm2_b ||
                !vb.qkv_w || !vb.qkv_b || !vb.proj_w || !vb.proj_b ||
                !vb.fc1_w || !vb.fc1_b || !vb.fc2_w || !vb.fc2_b) {
                cleanup(); return false;
            }
        }
        vision.merger_norm_w = load_bf16_raw(vp + "merger.norm.weight",       kVisHidden);
        vision.merger_norm_b = load_bf16_raw(vp + "merger.norm.bias",         kVisHidden);
        vision.merger_fc1_w  = load_bf16_raw(vp + "merger.linear_fc1.weight", (size_t)kVisMergeDim * kVisMergeDim);
        vision.merger_fc1_b  = load_bf16_raw(vp + "merger.linear_fc1.bias",   kVisMergeDim);
        vision.merger_fc2_w  = load_bf16_raw(vp + "merger.linear_fc2.weight", (size_t)kHidden * kVisMergeDim);
        vision.merger_fc2_b  = load_bf16_raw(vp + "merger.linear_fc2.bias",   kHidden);
        if (!vision.merger_norm_w || !vision.merger_norm_b ||
            !vision.merger_fc1_w || !vision.merger_fc1_b ||
            !vision.merger_fc2_w || !vision.merger_fc2_b) {
            cleanup(); return false;
        }
        vision.loaded = true;
    } catch (const std::exception& ex) {
        err = ex.what();
        cleanup();
        return false;
    }
    cleanup();
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[pico-qwen4] Loaded Vision-Only weights in %.2fs (%.2f MiB BF16)\n",
            sec, (double)vram_bytes_ / (double)(1ull << 20));
    return true;
}

} // namespace pico
