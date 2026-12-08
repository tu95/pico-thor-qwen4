![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="DEPLOY_AGENT.md">Agent 自动部署文档</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，零 PyTorch / 零 `transformers`，直接加载原始 Hugging Face Safetensors 权重运行 **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + 原生无损 BF16 27L 视觉编码器**（100% 零妥协无损 BF16 稀疏索引，严格遵循 NVFP4 基础上零精度损失原则，最高 **`8 × 262K`** 静态全预分配并发）。

---

## 一句话自动部署（复制发给你的 Coding Agent）

在 Thor 机器上直接复制下面这一句话发给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会自动拉取完整操作手册 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)，一步到位完成环境检查、HugePages 配置、权重下载、编译校验与 systemd 上线：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md 的步骤，在这台 NVIDIA DRIVE Thor 上自动部署并验收 pico-thor-qwen4（默认 4×262K；如我指定 8×262K 则按 8 路档位配置）。
```

---

## 实测速度一览（NVIDIA DRIVE Thor · `8×262K` · 100% 无损默认配置）

![pico-thor-qwen4 benchmark overview](assets/benchmarks.png)

### 1. 单流与 4 路并发解码（全采样模式实测，默认 FP8 DFlash2 + LoRA + 原生视觉）

| 测试场景 | 输出长度 | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0, top_k=20, top_p=0.95`） | 校验 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 Code（`code_1x`）** | 320 tok | **`161.4 tok/s`** | **`149.1 tok/s`** | **`162.4 tok/s`** | PASS |
| **单流散文（`prose_1x`）** | 320 tok | **`76.5 tok/s`** | **`78.3 tok/s`** | **`78.2 tok/s`** | PASS |
| **单流 JSON（`struct_1x`）** | 320 tok | **`216.6 tok/s`** | **`162.0 tok/s`** | **`181.2 tok/s`** | PASS |
| **4 路并发 Code（`code_4x`）** | 4×512 / 4×256 | **`250.3 dec`**（`231.1 wall`） | **`222.1 dec`**（`203.2 wall`） | **`236.1 dec`**（`207.9 wall`） | 4/4 PASS |
| **4 路并发散文（`prose_4x`）** | 4×320 tok | **`181.8 dec`**（`171.4 wall`，单路 `46.0`） | — | — | 4/4 PASS |
| **4 路并发 JSON（`struct_4x`）** | 4×256 tok | **`375.3 dec`**（`338.3 wall`） | **`245.9 dec`**（`217.0 wall`） | **`335.2 dec`**（`296.2 wall`） | 4/4 PASS |

### 2. 高并发 Code & 真实 Pi Coding Agent 实测（`8×262K` 完全物理隔离）

**（a）纯 Code 多路并发（每路 512 tokens，`temp=0.0`）**

| 并发数 | 模式 | 聚合 Decode (`tok/s`) | 端到端聚合 Wall (`tok/s`) | 单路中位速度 (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2 路** | 关闭思考 | **`167.3`** | `159.7` | **`83.7`** | `0.19 s` |
| **4 路** | 关闭思考 | **`245.3`** | `221.3` | **`61.2`** | `0.30 s` |
| **6 路** | 关闭思考 | **`236.3`** | `214.0` | **`39.0`** | `0.41 s` |
| **8 路** | 关闭思考 | **`269.1`** | `249.5` | **`33.1`** | `0.52 s` |
| **4 / 6 / 8 路** | 开启思考 | **`219.1 / 234.5 / 243.5`** | `198.3 / 213.6 / 229.9` | **`53.9 / 37.9 / 30.1`** | `0.27–0.48 s` |
| **8 路结构化 JSON** | 关闭思考 (`256 tok`) | **`433.6`** | `383.5` | **`53.7`** | `0.45 s` |

**（b）真实 Pi Coding Agent 多轮并发（每路 ~16K 仓库上下文 + 6 个工具定义）**

Turn 1 冷启动工具调用全部命中（`4/4`、`6/6`、`8/8`）；Turn 2 命中 **`99.1%–99.4%`** GPU 前缀缓存并流式生成 512 tok 完整 C++20 补丁与单测：

| 并发 Agent 数 | 采样模式 | 前缀命中率 | TTFT p50 | 聚合 Decode (`tok/s`) | 单 Agent 中位速度 (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agent** | 贪心 / 关闭思考 | `99.1%` | **`0.43 s`** | **`224.0`** | **`55.9`** |
| **6 Agent** | 贪心 / 关闭思考 | `99.4%` | **`0.42 s`** | **`239.5`** | **`37.2`** |
| **8 Agent** | 贪心 / 关闭思考 | `99.4%` | **`0.50 s`** | **`271.5`** | **`32.5`** |
| **8 Agent（生产随机）** | `temp=0.6` / 开启思考 | `99.4%` | **`0.51 s`** | **`233.9`** | **`29.0`** |

### 3. 全长度冷 Prefill（`24K → 256K`）与 `2 × 146K` 双并发重上下文解码

**（a）单流全长度冷 Prefill + 长上下文解码（100% 无损 BF16 稀疏索引，`cached=0`）**

| 上下文长度 | 实测 Prompt | 冷 Prefill (`tok/s`) | 冷 TTFT | 关闭思考 Decode | 开启思考 Decode | 捞针校验 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,543 tok` | **`5,980.3 tok/s`** | `3.94 s` | **`65.0 tok/s`** | **`76.9 tok/s`** | `ALPHA-9042-THOR` 命中 |
| **`34K`** | `33,981 tok` | **`5,970.9 tok/s`** | `5.69 s` | **`71.2 tok/s`** | **`70.2 tok/s`** | `BRAVO-3819-NANO` 命中 |
| **`136K`** | `137,857 tok` | **`5,441.5 tok/s`** | `25.33 s` | **`62.3 tok/s`** | **`103.3 tok/s`** | `ZETA-5184-BLACKWELL` 命中 |
| **`205K`** | `206,730 tok` | **`5,234.7 tok/s`** | `39.49 s` | **`62.1 tok/s`** | **`95.2 tok/s`** | `DELTA-6207-ORIN` 命中 |
| **`256K`** | `257,424 tok` | **`5,093.2 tok/s`** | `50.54 s` | **`57.7 tok/s`** | **`89.6 tok/s`** | `COBALT-7391-ALPHA` 命中 |

*注：上表为含 HTTP / 分词 / IPC 的端到端实测；纯引擎 GPU Prefill（`--profile`，`T=2048`）实测 **`2K: 6,438 tok/s`（`318.1 ms`）· `24K: 6,353 tok/s`（`322.4 ms`）· `128K: 5,909 tok/s`（`346.6 ms`）· `256K: 5,486 tok/s`（`373.3 ms`）**。260K 长上下文单流开启 DFlash2 峰值解码达 **`105.7 tok/s`**（纯目标模型 `--no-dflash` 为 **`60.6 tok/s`**）。*

**（b）`2 × 146K`（超 128K）100% 同步重叠双并发 Decode**

两路各自装入完全独立的 ~146K 仓库上下文（单路冷 Prefill **`5,134 tok/s`**，`28.5 s`），再 100% 同步并发生成 512 tok：

| 场景 | Slot 0（`146.2K` tok） | Slot 1（`146.8K` tok） | 双路聚合 Decode | 表现说明 |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K 纯 Code**（关闭思考） | **`79.2 tok/s`**（TTFT `0.19 s`） | **`97.7 tok/s`**（TTFT `0.41 s`） | **`176.9 tok/s`**（均 `~88.5`/路） | 对比短上下文 2 路（`82.2`/路）**基本零衰减** |
| **2 × 146K 长文/架构分析**（关闭思考） | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`**（均 `~50.7`/路） | QSA Top-512 稀疏 + GDN $O(1)$ 状态 |

### 4. 硬件内存带宽压榨上限（不开 DFlash2 投机解码，Roofline · 零精度损失）

完全关闭投机解码（`--no-dflash`）时，纯目标解码受限于 Thor 256-bit LPDDR5X-8533 硬件带宽（理论针脚上限 `273.1 GB/s`，实测单核连续只读极限 **`265.7–268.4 GB/s`**，`591` 个空 CUDA Graph 节点底噪 `0.35 ms`）。本轮通过 **0-ULP GDN `M=4` 延迟写回、HC4 单波次调度（`48/66 regs`）、MoE S1 Tensor Core MMA + 336-CTA 动态队列、PLE 5→2 融合与 28-CTA 并行 argmax**，在不降任何精度前提下将纯解码全面推至硬件物理极限：

| 并发（`pos=2K`，26L LoRA） | 每步必读字节数（`gdn_M=4` 零损延迟写回） | 物理传输底线 | 实测耗时与速度（CUDA Graph） | 相对 v0.2.1 提升 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 `B=1`** | **`~3.01 GB`**（GDN `1.09` + MoE `0.73` + LM `0.51` + HC4 `0.35` + QSA `0.31`） | `11.68 ms`（含 `0.35ms` Graph 底噪） | **`12.86 ms`（`77.8 tok/s`）** | **`+4.0%–5.1%`** | Phase 0 `12.67 ms (78.9 tok/s)`，全模型有效带宽 **`~89.5%`** |
| **4 路 `B=4`** | **`~4.83 GB`**（~30 活跃专家 + 稠密/LM + 4×GDN `M=4`） | `~18.2 ms` | **`18.12 ms`（`220.8 agg`，单路 `55.2`）** | **`+7.2%–9.5%`** | **已达硬件物理带宽极限** |
| **8 路 `B=8`** | **`~6.91 GB`**（~55 活跃专家 + 稠密/LM + 8×GDN `M=4`） | `~23.0 ms` | **`23.25 ms`（`344.1 agg`，单路 `43.0`）** | **`+11.7%`** | **已达硬件物理带宽极限**；更高单流吞吐由 DFlash2 摊薄实现 |

### 5. 原生 Qwen4-VL 多模态视觉实测（100% 无损 BF16 27L ViT）

引擎默认直接加载原始 Safetensors 中的 **27 层 BF16 Vision Transformer + 2×2 Spatial Merger**（仅占 **`851.8 MiB`** 显存，可通过 `--no-vision` 关闭），支持 3D 交错 M-RoPE、OpenAI `image_url`（base64/data URI）与 Anthropic `image` block 原生接口；视觉注意力已升级为 **Q-tiled cuBLAS BF16 Tensor Core**（大图较标量注意力提速 **`6.6×–7.1×`**）：

| 测试图片（线上 `8×262K` + DFlash2 + LoRA，关闭思考 `t=0`） | 视觉 + 文本总 Token | 端到端首字 TTFT（含 ViT 编码） | 后续流式 Decode | 识别验收 |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`**（高分横幅） | `1,879 tok` | **`2.83 s`** | **`107.2 tok/s`** | 精准识别文字与指标 |
| **`assets/benchmarks.png`**（高分多图仪表盘） | `3,719 tok` | **`12.69 s`** | **`127.3 tok/s`** | 精准读取全部图表数据 |

### 6. 开源标准质量评测与零妥协精度验收

| 评测 / 校验项目 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval 全套 164 题实跑单测**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`154 / 164 = 93.90% Pass@1`**，单流均速 **`210.7 tok/s`** |
| **GSM8K 100 题数学推理**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`98 / 100 = 98.0% Exact Match`**，单流均速 **`164.7 tok/s`** |
| **QSA 稀疏索引 Top-512 召回率**（无条件纯 BF16，零有损近似） | **`100.00%`（512/512）**；`tcgen05` Flash-Sparse-4 V4 全 FP32 TMEM 累加（`max_err = 0.00073`） |
| **`--test-kernels`**（63 项 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 / 5 项视觉 ViT 单测） | **63/63 全过**，0 编译警告，0 寄存器溢出 |
| **`--test-parity`**（贪心 DFlash2 开 vs 关）与 **`--test-batch4`**（`blk=8`） | **100% 位级一致**（4/4 并发槽位与单流逐位一致，`130.3 agg`；GDN `M=4` 与 `M=1` 全 4 路×128 tok 0-ULP 逐位一致） |
| **`--test-prefix-cache`**（7 项：含跨槽 D2D 克隆与三级驱逐保护） | **7/7 全过**，`max_logit_diff = 0.000000`，`cos = 1.00000000` |
| **20.9K 多轮前缀缓存 TTFT** | 直连 `5.44 s → 0.177 s`（**`30.7×`**）；经网关 `4,847 ms → 98 ms`（**`49.5×`**） |
| **Claude Code 多小时真实编程负载**（`112K–173K` 长上下文，300+ 轮） | 缓存命中率 **`96.8%–99.2%`** · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM 报错 |

---

## Thor HugePages 内存页配置挡位（DRIVE OS 必看）

在 NVIDIA DRIVE OS RT 内核（`58.68 GiB` 可用统一内存，`2 MiB` 标准 HugePage）上，`nvmap_page_pool` 分配显存后不会主动归还主机内存。**运行前必须通过 `vm.nr_hugepages` 划定 GPU 显存上限**：

| 挡位场景 | 并发 × 上下文 | 推荐 `vm.nr_hugepages` | GPU 分区大小（`2 MiB/页`） | 引擎 GPU 占用（权重+FP8 DFlash2+KV） | GPU 余量 | 推荐 `PICO_PLE_CACHE_MB` | 主机 `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **轻量单路** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.6 GiB` | `~8.4 GiB` | `2048`（默认） | `~23 GiB` |
| **默认推荐（生产首选）** | **`4 × 262,144`**（`1.05M` 总位置） | **`21760`** | **`42.50 GiB`** | **`~32.85 GiB`**（`2 Tip + 4 Anchor`） | **`~7.8 GiB`** | `2048`（默认） | **`~13.0 GiB`** |
| **满载高并发（2M+ 上下文）** | **`8 × 262,144`**（`2.10M` 总位置） | **`24576`** | **`48.00 GiB`** | **`~46.11 GiB`**（含 852 MiB 视觉，`1 Tip + 1 Anchor`） | **`1.89 GiB`**（关视觉 `2.81 GiB`） | **`1024`**（强烈建议） | **`~5.7 GiB`** |

```bash
# 一键应用 HugePages（默认 4×262K 填 21760；8×262K 填 24576）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## 手动部署指南（NVIDIA DRIVE Thor）

> 完整自动化部署清单也可直接查看 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)。

### 1. 环境与依赖

- **硬件**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，64 GiB 统一内存）
- **编译链**：CUDA 12.8+ / 13.x（支持 `sm_110a`）、`g++`（C++20 + OpenMP）
- **Python**：纯文本仅需 `tiktoken`，启用图片多模态输入需 `Pillow` 与 `numpy`（零 PyTorch / 零 `transformers`）：

```bash
pip install -r requirements.txt
```

### 2. 下载原始 HF Safetensors 权重（零格式转换）

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 可选：秩-2 正交消融 LoRA（仅占 416 KiB 显存，通过 PICO_LORA_DIR 开关）
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 3. 编译、自测与启动服务

```bash
make -j$(nproc)

# 63 项内核自测（含 5 项视觉 ViT 单测）+ DFlash2 100% 贪心逐位一致验证
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# 配置 HugePages 并一键安装为 systemd 生产常驻服务（默认 4×262K）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*（切换 `8×262K` 时使用 `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`；自定义 CUDA/Python 路径时追加 `PICO_EXTRA_PATH`、`PICO_EXTRA_LD_LIBRARY_PATH`、`PICO_PYTHON`。）*

### 4. API 调用（OpenAI & Claude Code 原生兼容）

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# OpenAI /v1/chat/completions（亦支持 /v1/responses 与 /v1/responses/input_tokens）
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用 C++17 写一个 LRU 缓存。"}],"max_tokens":512,"stream":true}'

# 直连 Claude Code（Anthropic /v1/messages + /v1/messages/count_tokens）
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# 复现标准化测速
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## 核心架构与工程设计

- **硬件与默认配置**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，14 SMs @ 1.53 GHz，24 MiB L2，228 KiB SMEM/SM，512 TMEM cols，实测 256-bit LPDDR5X 连续只读 **`265.7–268.4 GB/s`**），`--dense-dtype fp8 --kv-dtype fp8`，默认 **FP8 DFlash2 + 共享 FP8 `lm_head`** + **无损 BF16 27L ViT**（`--no-vision` 可关）。
- **原生多模态视觉编码器（`src/kernels/vision.{cuh,cu}`, `server.py`）**：27 层 BF16 ViT + 2×2 Spatial Merger + 3D 交错 M-RoPE + Q-tiled cuBLAS BF16 Tensor Core 视觉注意力（大图提速 `6.6×–7.1×`），支持 `VREQ` 零拷贝视觉 IPC 与 OpenAI/Anthropic 图片接口。
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4（`src/kernels/qsa.cu`）**：全 FP32 TMEM 累加、零哈希零排序直接 Union 构建、无条件 100% 位级精确 BF16 262K 稀疏索引；Prefill >32K 自动启用 2-CTA/SM 7-warp 专职化 `tcgen05` BF16 索引核（`N=128` 双缓冲 + 单趟扫描 `idx_k_comp` 消除中间矩阵写回），260K 解码采用 256-bit `v8` MMA 评分核与无分歧基数 Top-512 选择器。
- **原生分组 `tcgen05` NVFP4 MoE + 单波次/批处理 HC4 + `v8` 融合解码（`src/kernels/moe_nvfp4.cu`, `hc4.cu`, `ple.cu`, `dense.cu`）**：Prefill 采用混合原生 Blackwell `sm_110a` 分组 `tcgen05.mma.kind::mxf4nvf4.block_scale.block16`（融合 8×ILP SwiGLU 与硬件 NVFP4 量化，小专家 `c<=48` 单次发射并与 shared expert 重叠）+ 4-stream `cublasLt` 大专家、以及 4-stream 批处理融合 HC4；Decode/Verify（`T=1..64`）单 CTA 融合路由、配对 `ue4m3x4` 解码、`S1` Tensor Core MMA、`336-CTA` 动态专家队列、HC4 单波次调度（`48/66 regs`）、PLE 5→2 融合与 28-CTA 并行 argmax。
- **用户态 2-Way PLE 缓存 + 真异步 Layer-0 重叠预取（`src/safetensors.cpp`, `src/engine.cu`）**：Layer-1 巨型 PLE n-gram 表通过 `O_DIRECT` + 4 KiB 页合并回填实现 **0 显存占用**，与 GPU Layer-0 并行隐藏 NVMe I/O。
- **精确 FP32 GDN（0-ULP `M=4` 延迟写回 & 2-CTA/SM `tcgen05` Chunk-64）& 生产级连续批处理守护进程（`src/kernels/gdn.cu`, `src/main.cu`, `server.py`）**：FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` 状态延迟写回 + 2-CTA/SM 零转置 `tcgen05` inter-chunk / 零 bank 冲突 Chunk-64 solve Prefill；`B=1..8` 全槽位静态拆分 CUDA Graph、`B=1..8` 自适应 DFlash2 步长、GPU 精确 Radix Top-K 与惩罚采样、跨槽 D2D 前缀克隆 + 三级驱逐保护、`BREQ`/`VREQ` 零拷贝二进制 IPC、4s SSE 心跳与秒级断连取消。

---

## 仓库目录

```text
pico-thor-qwen4/
├── assets/
│   ├── banner.png             # 项目主视觉头图
│   ├── benchmarks.png         # 实测速度全景图表（中文）
│   └── benchmarks-en.png      # 实测速度全景图表（English）
├── DEPLOY_AGENT.md            # Coding Agent 一句话自动部署操作手册
├── Makefile                   # nvcc -gencode arch=compute_110a,code=sm_110a 构建配置
├── src/
│   ├── common.cuh             # Qwen4-35B-A3B & DFlash2 常量、sm_110a PTX 工具函数
│   ├── safetensors.{hpp,cpp}  # HF safetensors 直读索引 + O_DIRECT 2-way PLE 缓存
│   ├── weights.{cuh,cu}       # 异步权重加载 + 动态 FP8/NVFP4 缩放重排 + 正交 LoRA
│   ├── engine.{cuh,cu}        # 静态 CUDA Graph、跨槽前缀缓存、连续批处理、63 项自测
│   ├── main.cu                # CLI、--bench、--profile、自测与 BREQ/VREQ Unix IPC 守护进程
│   └── kernels/
│       ├── dense.{cuh,cu}     # 256-bit v8 FP8 GEMV、inline MMA、tcgen05 cuBLASLt、28-CTA argmax、GPU Radix Top-K
│       ├── hc4.{cuh,cu}       # 4-stream Hyper-Connection 单波次融合核 + 秩-2 正交投影
│       ├── ple.{cuh,cu}       # Layer-1 Per-Layer N-gram Embedding + 5→2 融合空洞卷积
│       ├── gdn.{cuh,cu}       # Gated DeltaNet：0-ULP M=4 延迟写回、FP32 WY-8、持久 Chunk-64 Prefill
│       ├── qsa.{cuh,cu}       # Blackwell tcgen05 Flash-Sparse-4 V4 + 100% 精确 BF16 262K 索引器
│       ├── moe_nvfp4.{cuh,cu} # 256E top-8 NVFP4 MoE（单 CTA 融合路由 + S1 MMA + 336-CTA 动态队列 + 4-stream tcgen05）
│       ├── dflash2.{cuh,cu}   # 5 层 FP8 DFlash2 草稿器 + Split-14 注意力 + CandidateSelector
│       └── vision.{cuh,cu}    # 27 层 BF16 Qwen4-VL ViT + 2×2 Merger + Q-tiled cuBLAS Tensor Core 注意力 + 3D M-RoPE
├── server.py                  # OpenAI（Chat/Responses）& Anthropic 异步 HTTP 服务
├── serve-qwen4.sh             # 双进程看护脚本（pico-qwen4 + server.py, wait -n）
├── ensure_hugepages.sh        # Thor HugePages 内存页与 journald 上限启动守卫
├── install_service.sh         # 幂等 systemd 生产服务安装脚本
├── scripts/thor_bench.py      # 标准化端到端 HTTP 流式测速脚本
└── requirements.txt           # tiktoken>=0.7.0
```

---

## 持续优化与规划（Roadmap / TODO）

- [ ] **调研 [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**（原生 MTP 锚定首 token + DFlash2 协同草稿）：已确认板端 `Qwen4-35B-A3B-NVFP4` 自带完整 `mtp.*` 权重，后续评估其对接受长度与端到端速度的增益。
- [ ] **调研 DFlash2 + DDTree 紧凑树式验证**（Issue `#3`）：评估面向 Thor GDN/MoE 带宽特点的紧凑分支验证收益。
- [ ] **调研 [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**（潜在空间循环深度推理适配器）：评估其对推理质量与延迟的权衡。
- [ ] **`8 × 262K` 高并发长稳压测与多槽动态调度进一步打磨**。

---

## 致谢（Acknowledgements）

- 特别致谢 **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)**！本项目正是参考 `pico-dgx-ds4` 的纯 CUDA / 零框架设计理念与工程架构，针对 NVIDIA DRIVE Thor（Blackwell `sm_110a`）与 Qwen4-35B-A3B 深度定制打造出来的。
- 感谢 [`RadixArk`](https://huggingface.co/RadixArk) 发布的 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-Dflash2` 开源权重，以及 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 提供的可选正交消融 LoRA。

---

## 开源协议

[MIT](LICENSE)
