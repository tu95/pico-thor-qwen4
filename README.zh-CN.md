# pico-thor-qwen4

[English README](README.md)

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，直读原始 Hugging Face Safetensors 运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2`**。

- **零磁盘权重转换**：直接读取原始 HF Safetensors，冷启动加载仅 **`21.9 s`**（Layer-1 PLE n-gram 嵌入表通过 `O_DIRECT` + 内存缓存按需直读，**0 显存占用**，且与 GPU Layer 0 异步重叠）。
- **逼近硬件带宽极限**：原生 Blackwell 256-bit `ld/st.global.v8.u32` 跑出 **`263.2 GB/s`** LPDDR5X 实测带宽，`VERIFY_T8` 端到端利用率达 **`91.7%`**，单流 **`148–212 tok/s`**，4 路并发 **`211–331 agg tok/s`**（真实生产 `temperature=1.0` 下经全 GPU Radix Top-K 拒绝校验仍达 **`202 agg tok/s`**）。
- **满额 `4 × 262,144` 并发上下文（`1,048,576` 总位置）** + **槽内 GPU 前缀缓存**（20K+ 长对话续写 TTFT 加速 **`49.5×`**，6/6 场景 `max_logit_diff = 0.00000` 100% 位级一致；含图场景按图像内容哈希精准匹配，杜绝同分辨率异图串缓存）。
- **原生多模态视觉（`Qwen4` 27L ViT + 2×2 PatchMerger）**：纯 CUDA/PTX `sm_110a` BF16 视觉编码器（占 `851.77 MiB` 显存，Blackwell `mma_bf16_m16n8k16` FlashAttention-2 零寄存器溢出，QSA 与 128 维 Indexer 完整 3D Interleaved `mRoPE` 与静态图 `rope_delta` 传播；可通过 `--no-vision` 按需关闭）。
- **轻量生产级 OpenAI + Anthropic 网关**（`server.py`）：零 PyTorch / 零 `transformers`（仅依赖 `tiktoken`、`Pillow`、`numpy` 与 Python 标准库），支持 `/v1/chat/completions`（含 `image_url`）、`/v1/messages`（含 `user` 与 `tool_result` 贴图）、`/v1/messages/count_tokens`、`/v1/responses/input_tokens`、流式多 `tool_calls`、4s SSE 保活心跳、客户端断连毫秒级取消与 **Claude Code** 贴图 / `Read` 读图直连。

---

## NVIDIA DRIVE Thor 实测性能

### 测试平台与现网配置

| 项目 | 参数 |
| --- | --- |
| **硬件平台** | NVIDIA DRIVE Thor（Blackwell `sm_110a`，14 SMs @ 1.53 GHz，24 MiB L2，228 KiB SMEM/SM，512 TMEM cols） |
| **内存配置** | `58.68 GiB` 统一内存 / `42.50 GiB` GPU HugePages carveout（`vm.nr_hugepages=21760`，0 swap） |
| **实测 LPDDR5X 带宽** | 128-bit `uint4` `238.6 GB/s` / 原生 256-bit `ld/st.global.v8.u32` **`263.2 GB/s`** |
| **目标模型** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)（`--dense-dtype fp8 --kv-dtype fp8`） |
| **投机草稿器** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（加载期动态转 FP8，接受长度 `0.000` 损失） |
| **可选消融 LoRA** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)（精确 FP32 秩-2 正交子空间投影，仅占 `416 KiB` 显存，零额外耗时） |
| **并发与显存/内存占用** | **`4 × 262,144`** KV + GPU 前缀缓存池（权重 `20.51 GiB` + KV/状态/缓存 `12.50 GiB` = `33.01 GiB`，余 **`7.97 GiB` GPU**；`pico-qwen4` RSS `689 MiB` + `server.py` `134 MiB`，余 **`~13 GiB` 主机可用内存**） |

### 1. 标准化端到端 HTTP 测速（`scripts/thor_bench.py`）

| 测试项 | Prompt / Output | 默认思考（`enable_thinking=true`, `t=0`） | 关闭思考（`enable_thinking=false`, `t=0`） | 生产随机采样（`temp=1.0, top_k=20, top_p=0.95`） | 捞针 / 校验 |
| --- | --- | ---: | ---: | ---: | --- |
| **`code_1x`**（单流 C++17 LRU 缓存） | 56 / 320 tok | **`148.3 tok/s`**（TTFT `0.127 s`） | **`163.9 tok/s`**（TTFT `0.118 s`） | **`122.6 tok/s`**（关思考） | PASS |
| **`prose_1x`**（单流英文技术散文） | 56 / 320 tok | **`74.0 tok/s`**（TTFT `0.112 s`） | — | — | PASS |
| **`struct_1x`**（单流 12 条 JSON 数组） | 61 / 320 tok | **`141.1 tok/s`**（TTFT `0.140 s`） | **`201.0–212.0 tok/s`**（`1.62–1.71 s`） | — | PASS |
| **`code_4x`**（4 路并发 Python，256 tok） | 4×49 / 1,024 tok | **`211.1 agg tok/s`**（`4.85 s`，单路 ~58） | **`223.0 agg tok/s`**（`4.59 s`，单路 ~60） | **`202.4 agg tok/s`**（`5.06 s`，单路 ~56） | 4/4 PASS |
| **`code_4x`（长输出）**（4 路并发 Python，512 tok） | 4×49 / 2,048 tok | — | **`263.6 agg tok/s`**（`7.77 s`，单路 ~70） | **`201.0 agg tok/s`**（`10.19 s`，思考） | 4/4 PASS |
| **`prose_4x`**（4 路并发技术散文，256 tok） | 4×46 / 1,024 tok | **`191.3 agg tok/s`**（`5.35 s`，单路 ~55） | — | **`181.7 agg tok/s`**（`5.63 s`，单路 ~50） | 4/4 PASS |
| **`struct_4x`**（4 路并发 JSON，256 tok） | 4×61 / 1,024 tok | — | **`331.0 agg tok/s`**（`3.09 s`，单路 ~92） | — | 4/4 PASS |
| **`prefill_24k`**（23.6K 冷 Prefill + 捞针） | 23,583 / 37 tok | Prefill **`3,996.1 tok/s`** · Decode **`115–185 tok/s`**（TTFT `5.90 s`） | — | — | `ALPHA-9042-THOR` 精准命中 |
| **`prefill_96k`**（94.1K 冷 Prefill + 捞针） | 94,147 / 41 tok | Prefill **`3,330.5–3,400.7 tok/s`** · Decode **`101.8–104.7 tok/s`** | — | — | `OMEGA-7731-BLACKWELL` 精准命中 |
| **`prefill_149k`**（149K 冷 Prefill + 捞针*） | 149K / 45 tok | Prefill **`3,217.6 tok/s`** · Decode **`67.4 tok/s`**（TTFT `46.32 s`） | — | — | `THOR-4250-OK` 精准命中 |

*\*`prefill_149k` 为 `v8.u32` 压榨前基线实测。*

### 2. 静态 CUDA Graph 内核剖析（`--profile`）

| 阶段 | 优化前基线 | 当前（`v8.u32` + P0/P1/P2 拆分图） | 提升 / 说明 |
| --- | ---: | ---: | --- |
| **`DECODE_T1`**（`B=1`，无 DFlash2） | `18.93 ms`（`52.8 tok/s`） | **`13.68 ms`（`73.1 tok/s`）** | **`+38.4%`**（Layer 0 重叠 PLE） |
| **`VERIFY_T8`**（`B=1`，8-token 验证） | `32.02 ms` | **`21.09 ms`** | **`+51.8%`**（`~92%` 硬件带宽上限） |
| **`DFlash2_draft7`**（`B=1`，5L+LM+Selector） | `6.96 ms` | **`3.46 ms`** | **`2.01×`**（零损） |
| **`VERIFY_T8 + DFlash2_draft7`**（`B=1`） | `38.98 ms` | **`24.55 ms`** | **`+58.8%`** |
| **`BATCH4 DEC1`**（`B=4, blk=1, T=4`） | — | **`20.22 ms`** | 极端 `AL=1.0` 保底 **`198 agg tok/s`** |
| **`BATCH4 VER4 + DF4`**（`B=4, blk=4, T=16`） | `~115 ms`（旧 `blk=8` eager） | **`31.54 + 4.03 = 35.57 ms`** | **`M_TILES=2` 甜点**（`COMMIT4=2.28 ms` 完全隐藏） |
| **`BATCH4 VER8 + DF8`**（`B=4, blk=8, T=32`，贪心） | `~115 ms`（旧 eager） | **`56.67 + 7.72 = 64.39 ms`** | **`1.79×`**（`M_TILES=4` 单遍复用） |
| **`BATCH4 VER8_STOCH`**（`B=4, blk=8`, `temp>0`） | `+30–40 ms` CPU 回传扫描 | **`57.16 ms`（仅 `+0.49 ms` GPU Radix Top-K）** | **提速 `~80×`**，零 Host logits 回传 |
| **`PREFILL_2048` / `PREFILL_24K`** | `403.5 / 430.7 ms` | **`400.33 / 430.97 ms`** | **`5,116 / 4,752 tok/s`** |

### 3. GPU 前缀缓存与真实生产稳定性

| 校验 / 实网指标 | 实测结果 |
| --- | --- |
| **`--test-kernels`**（46 项 `sm_110a` PTX / MMA / WY / QSA / NVFP4 / ViT FlashAttention-2 / GPU Radix Top-K / `v8` Commit 单测） | **46/46 全过**，0 编译警告，0 寄存器溢出 |
| **`--test-vision`**（真实 333 个视觉权重 vs PyTorch Golden：`224×224`、`512×256`、双图批处理） | **3/3 全过**（`cos = 0.99942–0.99967`，`512×256` 编码仅 `27.9 ms`） |
| **`--test-parity`**（贪心 DFlash2 开/关）与 **`--test-batch4`**（`blk=8`） | **100% 逐位一致**（4/4 槽位与单流逐位一致） |
| **`--test-prefix-cache`**（6 项：对齐 Tip、非对齐 `pos%4==1`、Anchor 重试、断连续传、Dense 精确） | **`max_logit_diff = 0.00000`**，`cos = 1.00000000` |
| **20.9K 多轮续写 TTFT** | 直连 `5.44 s → 0.177 s`（**`30.7×`**）；经网关 `4,847 ms → 98 ms`（**`49.5×`**） |
| **47K Prefill 中途断连取消与续传** | `3.5 s` 秒停释放槽位，重试直接复用 `18,432` cached tokens |
| **Claude Code 连续多小时真实编程负载**（`112K–173K` 长上下文，300+ 轮） | 缓存命中率 **`96.8%–99.2%`** · `pf_p50 = 356–574 ms` · `/health 7.8–11.3 ms` · `0` nvmap/OOM 报错 |

---

## 部署指南（NVIDIA DRIVE Thor）

### 1. 环境准备

- **硬件**：NVIDIA DRIVE Thor（`sm_110a`，64 GiB 统一内存可满跑 `4 × 262K`）
- **编译链**：CUDA 12.8+ / 13.x（支持 `sm_110a`）、`g++`（C++20 + OpenMP）
- **Python 依赖**：仅需 `tiktoken`、`Pillow`、`numpy`（无需 PyTorch / `transformers`）：

```bash
pip install -r requirements.txt
```

### 2. 下载原始 HF Safetensors 权重（无需任何转换）

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# 可选（强烈推荐）：DFlash2 投机草稿模型（单流提速 ~2x）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/Qwen4-35B-A3B-Dflash2

# 可选：秩-2 正交消融 LoRA（仅占 416 KiB 显存，通过 PICO_LORA_DIR 一键开关）
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 3. 编译与内置自测

```bash
make -j$(nproc)

# 1) 46 项内核单元测试
./build/pico-qwen4 --test-kernels

# 1b) 可选：与官方 PyTorch Golden 张量做视觉数值对齐校验
# python3 scripts/export_vision_golden.py --model models/Qwen4-35B-A3B-NVFP4 --out /tmp/vision_golden.bin
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --test-vision /tmp/vision_golden.bin

# 2) 验证 DFlash2 100% 贪心逐位一致
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128

# 3) 验证 6/6 GPU 前缀缓存 0.00000 零误差
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-prefix-cache

# 4) 运行 CUDA Graph 分模块耗时剖析
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --profile
```

### 4. 配置 Thor HugePages 显存分区（DRIVE OS 关键步骤）

DRIVE OS RT 内核的 `nvmap_page_pool` 分配后不归还主机内存，建议预留 `21760 × 2 MiB`（`42.50 GiB`）HugePages，既可完整容纳 `4 × 262,144` KV/前缀缓存池（GPU 仍余 `~7.97 GiB`），又可保证主机保有 `~13 GiB` 真实可用内存：

```bash
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
```

### 5. 启动服务（前台调试或 `systemd` 生产常驻）

**前台启动：**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_DENSE_DTYPE=fp8 \
PICO_KV_DTYPE=fp8 \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
PICO_PORT=8000 \
./serve-qwen4.sh
```

*（如需加载可选 LoRA，追加 `PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA"`；视觉默认开启，占 `851.77 MiB` 显存，纯文本部署可传 `PICO_EXTRA_ARGS="--no-vision"` 关闭，亦可通过 `PICO_MAX_PIXELS`（默认 `4194304`）调节最大图片分辨率；若 CUDA / Python 安装在非默认目录，可通过 `PICO_EXTRA_PATH`、`PICO_EXTRA_LD_LIBRARY_PATH`、`PICO_PYTHON` 指定。）*

**一键安装 `systemd` 生产服务（含 `wait -n` 双进程看护、开机 HugePages 守卫与 `journald` 64M 内存封顶）：**
```bash
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 \
PICO_MAX_CONTEXT=262144 \
./install_service.sh

# 查看服务状态与日志
systemctl status qwen4.service
journalctl -u qwen4.service -f
```

### 6. 接口调用与复现基准测试

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# OpenAI 接口调用
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用 C++17 写一个 LRU 缓存。"}],
    "max_tokens": 512,
    "stream": true
  }'

# 直连 Claude Code（Anthropic /v1/messages 接口）
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# 复现标准化 HTTP 测速
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --out bench_results.json
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## 多路并发架构与零损优化（已全部落地验证）

Qwen4-35B-A3B 的稠密权重仅 `2.35 GB`（11.5%），256 个路由 NVFP4 专家占 `18.12 GB`（88.5%）。单路开启 DFlash2（`blk=8`）时实际上已处于 `M=8` 批量（稠密权重提前摊薄 8 倍），直接扩到 4 路（`M=32`）每层激活专家并集暴涨至 `~130–155` 个。以下四项 100% 零精度损失并发优化均已完成并实测验收：

- [x] **GPU 端精确 Radix Top-K（`1 <= K <= 256`）与投机拒绝校验**（`dense.cu`）：单遍扫描 + FP64 softmax/top-p，支持贪心/随机混合批处理，仅增 **`+0.49 ms`**，彻底消除 `temperature > 0` 下 Host logits 回传（`code_4x` `temp=1.0` 从 `~125 → 202.4 agg tok/s`）
- [x] **并发自适应因果 DFlash2 步长**（`engine.cu`）：`B=1..2` 保持 `blk=8`；`B=3..4` 默认落入 `M_TILES=2` 甜点（`blk=4`，`35.57 ms/步` 对比 `blk=8` `64.39 ms`），低接受率（`mean_ema_al < 1.65`）自动切 `blk=1`（`20.22 ms`）并定期探测 `blk=4`，近复写场景（`>= 6.5`）自动升回 `blk=8`；支持环境变量 `PICO_BATCH_BLK={1,4,6,8,auto}`
- [x] **`B=1..4` 全槽位排列通用静态拆分 CUDA Graph**（`BatchStepMeta`）：Embed + Layer 0 图与 CPU 去重/LBA 排序批量 PLE 查找并行重叠，随后执行 Layer 1..39 + 3D-Grid GDN/QSA/DFlash2/并行 CTA Selector + 静态图 256-bit `v8.u32` GDN 提交（`COMMIT4 = 2.28 ms` 完全隐藏于 DFlash2 内）
- [x] **零溢出 `M_TILES=2/4` FP8 MMA、8-wave HC4、单遍复用 `M_TILES=2/4` NVFP4 MoE**，以及 `server.py` `/v1/messages/count_tokens` 与 `/v1/responses/input_tokens` 路由

---

## 开源协议

[MIT](LICENSE)
