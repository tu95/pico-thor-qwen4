#include "safetensors.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main() {
    pico::SafetensorsRepo target, df2;
    std::string err;
    const std::string nv_dir = "../qwen4-weights/Qwen4-35B-A3B-NVFP4";
    const std::string df_dir = "../qwen4-weights/Qwen4-35B-A3B-Dflash2";

    if (!target.open(nv_dir, err)) {
        fprintf(stderr, "FAIL target open: %s\n", err.c_str());
        return 1;
    }
    if (!df2.open(df_dir, err)) {
        fprintf(stderr, "FAIL df2 open: %s\n", err.c_str());
        return 1;
    }
    printf("target: %zu shards, %zu tensors\n", target.files().size(), target.tensors().size());
    printf("dflash2: %zu shards, %zu tensors\n", df2.files().size(), df2.tensors().size());

    pico::PleDiskReader ple;
    if (!ple.init(target, err)) {
        fprintf(stderr, "FAIL ple init: %s\n", err.c_str());
        return 1;
    }
    printf("PLE init OK: shard_rows=%lld weight_scale=%.10g\n",
           (long long)ple.shard_rows(), ple.weight_scale());

    // Test exact EOS segment handling + PLE n-gram lookup
    int32_t prev[2] = {248044, 248044};
    int32_t ids[6] = {100, 200, 248044, 300, 400, 500};
    int64_t rows[6 * 16];
    ple.compute_ngram_rows(prev, ids, 6, rows);
    for (int t = 0; t < 6; ++t) {
        printf("t=%d tok=%d: h0=%lld h8=%lld\n",
               t, ids[t], (long long)rows[t * 16 + 0], (long long)rows[t * 16 + 8]);
    }
    std::vector<uint16_t> out(6 * 2048);
    ple.lookup_bf16(prev, ids, 6, out.data());
    double sum = 0.0, max_abs = 0.0;
    for (uint16_t h : out) {
        float v = bf16_to_f32(h);
        sum += std::fabs(v);
        if (std::fabs(v) > max_abs) max_abs = std::fabs(v);
    }
    printf("PLE lookup 6 tokens OK: mean_abs=%.6g max_abs=%.6g\n", sum / out.size(), max_abs);
    return 0;
}
