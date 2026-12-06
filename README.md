![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="DEPLOY_AGENT.md">Agent 自动部署文档</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，零 PyTorch / 零 `transformers`，直接加载原始 Hugging Face Safetensors 权重运行 **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2`**（100% 零妥协无损 BF16 稀疏索引，最高 **`8 × 262K`** 静态全预分配并发）。

---

## 一句话自动部署（复制发给你的 Coding Agent）

在 Thor 机器上直接复制下面这一句话发给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会自动拉取完整操作手册 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)，一步到位完成环境检查、HugePages 配置、权重下载、编译校验与 systemd 上线：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md 的步骤，在这台 NVIDIA DRIVE Thor 上自动部署并验收 pico-thor-qwen4（默认 4×262K；如我指定 8×262K 则按 8 路档位配置）。
```

---

## 实测速度一览（NVIDIA DRIVE Thor · `8×262K` · 100% 无损默认配置）

![pico-thor-qwen4 benchmark overview](assets/benchmarks.png)

### 1. 单流与 4 路并发解码（全采样模式实测，默认 FP8 DFlash2 + LoRA）

| 测试场景 | 输出长度 | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0, top_k=20, top_p=0.95`） | 校验 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 Code（`code_1x`）** | 320 tok | **`164.3 tok/s`** | **`157.6 tok/s`** | **`126.7 tok/s`** | PASS |
| **单流散文（`prose_1x`）** | 320 tok | **`81.3 tok/s`** | **`84.6 tok/s`** | **`74.7 tok/s`** | PASS |
| **单流 JSON（`struct_1x`）** | 320 tok | **`206.6 tok/s`** | **`153.0 tok/s`** | **`152.7 tok/s`** | PASS |
| **4 路并发 Code（`code_4x`）** | 4×512 / 4×256 | **`254.8 dec`**（`235.9 wall`） | **`230.9 dec`**（`204.8 wall`） | **`229.8 dec`**（`214.7 wall`） | 4/4 PASS |
| **4 路并发 JSON（`struct_4x`）** | 4×256 tok | **`317.0 dec`**（`289.2 wall`） | **`273.0 dec`**（`243.3 wall`） | **`276.6 dec`**（`233.0 wall`） | 4/4 PASS |

### 2. 高并发 Code & 真实 Pi Coding Agent 实测（`8×262K` 完全物理隔离）

**（a）纯 Code 多路并发（每路 512 tokens，`temp=0.0`）**

| 并发数 | 模式 | 聚合 Decode (`tok/s`) | 端到端聚合 Wall (`tok/s`) | 单路中位速度 (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2 路** | 关闭思考 | **`164.3`** | `136.9` | **`82.2`** | `0.27 s` |
| **4 路** | 关闭思考 | **`254.8`** | `235.9` | **`64.1`** | `0.26 s` |
| **6 路** | 关闭思考 | **`252.8`** | `234.1` | **`40.8`** | `0.32 s` |
| **8 路** | 关闭思考 | **`278.0`** | `257.5` | **`35.0`** | `0.39 s` |
| **4 / 6 / 8 路** | 开启思考 | **`218.8 / 211.8 / 241.0`** | `205.2 / 202.6 / 229.2` | **`54.3 / 34.9 / 30.0`** | `0.25–0.39 s` |
| **8 路结构化 JSON** | 关闭思考 (`256 tok`) | **`433.8`** | `386.4` | **`54.6`** | `0.46 s` |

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
| **`24K`** | `23,599 tok` | **`5,682.3 tok/s`** | `4.15 s` | **`77.2 tok/s`** | **`101.4 tok/s`** | `ALPHA-9042-THOR` 命中 |
| **`34K`** | `34,170 tok` | **`5,373.6 tok/s`** | `6.36 s` | **`75.8 tok/s`** | **`108.8 tok/s`** | 精准命中 |
| **`136K`** | `136,414 tok` | **`5,145.9 tok/s`** | `26.51 s` | **`76.8 tok/s`** | **`83.5 tok/s`** | 精准命中 |
| **`205K`** | `204,576 tok` | **`4,961.1 tok/s`** | `41.24 s` | **`60.7 tok/s`** | **`90.6 tok/s`** | 精准命中 |
| **`256K`** | `256,414 tok` | **`4,825.3 tok/s`** | `53.14 s` | **`67.5 tok/s`** | **`93.1 tok/s`** | `COBALT-7391-ALPHA` 命中 |

*注：260K 长上下文单流开启 DFlash2 峰值解码达 **`105.7 tok/s`**（纯目标模型 `--no-dflash` 为 **`60.6 tok/s`**）。*

**（b）`2 × 146K`（超 128K）100% 同步重叠双并发 Decode**

两路各自装入完全独立的 ~146K 仓库上下文（单路冷 Prefill **`5,134 tok/s`**，`28.5 s`），再 100% 同步并发生成 512 tok：

| 场景 | Slot 0（`146.2K` tok） | Slot 1（`146.8K` tok） | 双路聚合 Decode | 表现说明 |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K 纯 Code**（关闭思考） | **`79.2 tok/s`**（TTFT `0.19 s`） | **`97.7 tok/s`**（TTFT `0.41 s`） | **`176.9 tok/s`**（均 `~88.5`/路） | 对比短上下文 2 路（`82.2`/路）**基本零衰减** |
| **2 × 146K 长文/架构分析**（关闭思考） | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`**（均 `~50.7`/路） | QSA Top-512 稀疏 + GDN $O(1)$ 状态 |

### 4. 硬件内存带宽压榨上限（不开 DFlash2 投机解码，Roofline）

完全关闭投机解码（`--no-dflash`）时，纯目标解码受限于 Thor 实测 256-bit LPDDR5X 硬件带宽天花板（**`263.2 GB/s`**）。**4 路与 8 路并发已压榨至 `96–98%` 物理带宽极限，纯目标解码基本已到头**：

| 并发 | 每步必读字节数（权重 + GDN 状态） | `263.2 GB/s` 物理理论上限 | 实测耗时与速度 | 硬件带宽利用率 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 `B=1`** | **`~3.05 GB`**（稠密/LM `2.35` + 8 活跃专家 `0.57` + GDN `0.13`） | `11.6 ms`（`86.3 tok/s`） | **`13.52 ms`（`74.0 tok/s`）** | **`85.8%`** | `LM Head 99.6%`、`GDN 98%`；余量在 `HC4×80` 与 `MoE T=1` |
| **4 路 `B=4`** | **`~5.02 GB`**（~30 活跃专家 `2.12` + 稠密/LM `2.40` + 4×GDN `0.50`） | `19.1 ms`（`210 agg`） | **`19.39 ms`（`206 agg`）** | **`98.2%`** | **已达硬件物理带宽极限** |
| **8 路 `B=8`** | **`~7.29 GB`**（~55 活跃专家 `3.89` + 稠密/LM `2.40` + 8×GDN `1.00`） | `~25.0 ms`（`~320 agg`） | **`25.94 ms`（`308 agg`）** | **`~96–98%`** | **已达硬件物理带宽极限**；更高吞吐由 DFlash2 摊薄实现 |

### 5. 开源标准质量评测与零妥协精度验收

| 评测 / 校验项目 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval 全套 164 题实跑单测**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`154 / 164 = 93.90% Pass@1`**，单流均速 **`210.7 tok/s`** |
| **GSM8K 100 题数学推理**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`98 / 100 = 98.0% Exact Match`**，单流均速 **`164.7 tok/s`** |
| **QSA 稀疏索引 Top-512 召回率**（无条件纯 BF16，零有损近似） | **`100.00%`（512/512）**；`tcgen05` Flash-Sparse-4 V4 全 FP32 TMEM 累加（`max_err = 0.00073`） |
| **`--test-kernels`**（58 项 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 单测） | **58/58 全过**，0 编译警告，0 寄存器溢出 |
| **`--test-parity`**（贪心 DFlash2 开 vs 关）与 **`--test-batch4`**（`blk=8`） | **100% 位级一致**（11/11 单流，4/4 并发槽位与单流逐位一致） |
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
| **满载高并发（2M+ 上下文）** | **`8 × 262,144`**（`2.10M` 总位置） | **`24576`** | **`48.00 GiB`** | **`~45.19 GiB`**（自动 `1 Tip + 1 Anchor`） | **`2.81 GiB`** | **`1024`**（强烈建议） | **`~6.1 GiB`** |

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
- **Python**：仅需 `tiktoken`（零 PyTorch / 零 `transformers`）：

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

# 58 项内核自测 + DFlash2 100% 贪心逐位一致验证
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

- **硬件与默认配置**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，14 SMs @ 1.53 GHz，24 MiB L2，228 KiB SMEM/SM，512 TMEM cols，实测 256-bit LPDDR5X **`263.2 GB/s`**），`--dense-dtype fp8 --kv-dtype fp8`，默认 **FP8 DFlash2 + 共享 FP8 `lm_head`**（`PICO_DF2_NVFP4=0`，零额外量化、省 `170 MiB` 显存）。
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4（`src/kernels/qsa.cu`）**：全 FP32 TMEM 累加、零哈希零排序直接 Union 构建、无条件 100% 位级精确 BF16 262K 稀疏索引，260K 解码采用 256-bit `v8` MMA 评分核与无分歧基数 Top-512 选择器。
- **4 流 L2 常驻 `tcgen05` NVFP4 MoE + `v8` 融合解码（`src/kernels/moe_nvfp4.cu`）**：Prefill 4 流并发 NVFP4 + 重叠共享专家；Decode/Verify（`T=1..64`）单 CTA 融合 TopK8+Count+Prefix+Scatter、原生 256-bit `v8` GateUp 与零原子确定性树状规约；`cuBLASLt` `tcgen05` FP8 下探至 `M>=48`。
- **用户态 2-Way PLE 缓存 + 真异步 Layer-0 重叠预取（`src/safetensors.cpp`, `src/engine.cu`）**：Layer-1 巨型 PLE n-gram 表通过 `O_DIRECT` + 4 KiB 页合并回填实现 **0 显存占用**，与 GPU Layer-0 并行隐藏 NVMe I/O。
- **精确 FP32 GDN & 生产级连续批处理守护进程（`src/kernels/gdn.cu`, `src/main.cu`, `server.py`）**：FP32 2-Row `v8.u32` GDN WY-8 + 持久 Chunk-64 Prefill；`B=1..8` 全槽位静态拆分 CUDA Graph、`B=1..8` 自适应 DFlash2 步长、GPU 精确 Radix Top-K 与惩罚采样、跨槽 D2D 前缀克隆 + 三级驱逐保护、`BREQ` 零拷贝二进制 IPC、4s SSE 心跳与秒级断连取消。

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
│   ├── engine.{cuh,cu}        # 静态 CUDA Graph、跨槽前缀缓存、连续批处理、58 项自测
│   ├── main.cu                # CLI、--bench、--profile、自测与 BREQ Unix IPC 守护进程
│   └── kernels/
│       ├── dense.{cuh,cu}     # 256-bit v8 FP8 GEMV、inline MMA、tcgen05 cuBLASLt、GPU Radix Top-K/Penalties
│       ├── hc4.{cuh,cu}       # 4-stream Hyper-Connection 融合核 + 秩-2 正交投影
│       ├── ple.{cuh,cu}       # Layer-1 Per-Layer N-gram Embedding + 空洞卷积
│       ├── gdn.{cuh,cu}       # Gated DeltaNet：v8 T=1、FP32 WY-8、持久 Chunk-64 Prefill
│       ├── qsa.{cuh,cu}       # Blackwell tcgen05 Flash-Sparse-4 V4 + 100% 精确 BF16 262K 索引器
│       ├── moe_nvfp4.{cuh,cu} # 256E top-8 NVFP4 MoE（单 CTA 融合路由 + v8 解码 + 4-stream tcgen05）
│       └── dflash2.{cuh,cu}   # 5 层 FP8 DFlash2 草稿器 + Split-14 注意力 + CandidateSelector
├── server.py                  # OpenAI（Chat/Responses）& Anthropic 异步 HTTP 服务
├── serve-qwen4.sh             # 双进程看护脚本（pico-qwen4 + server.py, wait -n）
├── ensure_hugepages.sh        # Thor HugePages 内存页与 journald 上限启动守卫
├── install_service.sh         # 幂等 systemd 生产服务安装脚本
├── scripts/thor_bench.py      # 标准化端到端 HTTP 流式测速脚本
└── requirements.txt           # tiktoken>=0.7.0
```

---

## 持续优化与规划（Roadmap / TODO）

- [ ] **调研 [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**（尚未开始研究）：后续将评估该 DMTP 方案在 Thor 平台上的推理速度、投机接受率与可用性收益。
- [ ] **调研 [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**（尚未开始研究）：后续将评估该 Loop4-HC 架构变体在推理速度、上下文质量与端侧可用性方面的适配可行性。
- [ ] **`8 × 262K` 高并发长稳压测与多槽动态调度进一步打磨**。

---

## 致谢（Acknowledgements）

- 特别致谢 **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)**！本项目正是参考 `pico-dgx-ds4` 的纯 CUDA / 零框架设计理念与工程架构，针对 NVIDIA DRIVE Thor（Blackwell `sm_110a`）与 Qwen4-35B-A3B 深度定制打造出来的。
- 感谢 [`RadixArk`](https://huggingface.co/RadixArk) 发布的 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-Dflash2` 开源权重，以及 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 提供的可选正交消融 LoRA。

---

## 开源协议

[MIT](LICENSE)
