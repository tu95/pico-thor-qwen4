![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="DEPLOY_AGENT.md">Agent 自动部署文档</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.5.0">Release v0.5.0</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，零 PyTorch / 零 `transformers`，直接加载原始 Hugging Face Safetensors 权重运行 **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + 原生无损 BF16 27L 视觉编码器**（100% 零妥协无损 BF16 稀疏索引，严格遵循 NVFP4 基础上零精度损失原则，最高 **`8 × 262K`** 静态全预分配并发，生产推荐 **`4 × 262K`** 甜点档位）。

**`v0.5.0` 新特性（Prefill Wave-5 全链路零损提速）**：
- **全链路 256-bit `v8` 零共享内存预处理 + 2D TMA `tcgen05` NVFP4 MoE + 精确 512 种子索引 + 2D 并行 PLE**：严格遵守 **在 NVFP4 基础上一点精度都不能降**（`63/63 --test-kernels`、`--test-parity` 11/11 / `--test-batch4` 4/4 100% 逐位一致、`--test-prefix-cache` 7/7 `max_logit_diff=0`），将纯引擎 Prefill 全面推进至 **2K 与 256K 满上下文双破 8,000+ tok/s**——**`8,595 tok/s @ 4K/24K`（较 `v0.3.0` `+15.3%`）**、**`8,321 tok/s @ 4K/128K`（`+17.5%`）**、**`8,001 tok/s @ 4K/256K`（`+22.2%`）**、**`8,054 tok/s @ 2K/24K`（`+13.6%`）**；端到端 HTTP 冷 Prefill 达 **`7,570 tok/s @ 24K`（`3.11 s`）、`7,594 tok/s @ 34K`（`4.48 s`）、`6,867 tok/s @ 136K`（`20.22 s`）、`6,366 tok/s @ 256K`（`40.87 s`）**（10/10 捞针全中），`2×146K` 并发 Code 达 **`173.5 agg`**，4 路 Code **`284.0 agg`（单路中位 `70.8 tok/s`）**、8 路 Pi Agent **`322.2 agg`（单路 `40.1 tok/s`）**。
- **内置零依赖 Prometheus `/metrics` + 自包含离线 CUDA 13 + `cuBLAS 13.11` 运行时（GitHub Release `v0.5.0`）**：原生导出 `pico_qwen4_*` 与 `vllm:*` 兼容监控指标；哪怕在**纯新原厂 CUDA 12.x DRIVE OS Thor 车机**（无 CUDA 13 / `nvcc` / `g++`）上，运行 `./scripts/setup_cuda13_thor.sh` 即可用户态免刷机拉取 CUDA 13.2 前向兼容层 + `cuBLAS 13.11.0.59` + 预编译 `v0.5.0` 二进制，零环境变量开箱直跑（源码重编可加 `--with-toolkit`）。

---

## 一句话自动部署（复制发给你的 Coding Agent）

在任意 NVIDIA DRIVE Thor 机器（含纯新原厂 CUDA 12.x 车机）上，直接复制下面这一句话发给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会自动拉取完整操作手册 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)，从 Release `v0.5.0` 获取离线 CUDA 13 + `cuBLAS 13.11` 运行时并一步完成环境检查、HugePages 配置、权重下载、零损校验与 systemd 上线：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md 的步骤，在这台 NVIDIA DRIVE Thor 上自动部署并验收 pico-thor-qwen4：从 GitHub Release v0.5.0 拉取离线 CUDA 13 + cuBLAS 13.11 运行时与预编译引擎（免刷机、无需改系统驱动），默认按 4×262K 甜点档位部署（如我指定 8×262K 再按 8 路配置）。
```

---

## 实测速度一览（NVIDIA DRIVE Thor · `v0.5.0` · Wave-5 全链路 256-bit `v8` + 2D TMA `tcgen05` · 100% 无损默认配置）

![pico-thor-qwen4 benchmark overview](assets/benchmarks.png)

> **关于生产档位甜点（`4×262K` vs `8×262K`）**：下表均在最严苛的满配 **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 视觉** 下实测。实测可见 **4 路是最佳甜点**：4 路聚合吞吐已达 **`283.4–284.0 tok/s`** 且单路体验高达 **`70.8–71.5 tok/s`**，同时保留 `~7.8 GiB` GPU 与 `~13.0 GiB` 主机余量；继续升到 8 路总吞吐升至 `300–322 tok/s`，而单路体验降至 `37–40 tok/s`。

### 1. 单流与 4 路并发解码（全采样模式实测，默认 FP8 DFlash2 + LoRA + 原生视觉）

| 测试场景 | 输出长度 | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0, top_k=20, top_p=0.95`） | 校验 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 Code（`code_1x`）** | 320 tok | **`168.8 tok/s`** | **`126.1 tok/s`** | **`144.2 tok/s`** | PASS |
| **单流散文（`prose_1x`）** | 320 tok | **`74.7 tok/s`** | **`91.6 tok/s`** | **`75.5 tok/s`** | PASS |
| **单流 JSON（`struct_1x`）** | 320 tok | **`205.3 tok/s`** | **`184.0 tok/s`** | **`200.4 tok/s`** | PASS |
| **4 路并发 Code（`code_4x`）** | 4×512 / 4×256 | **`226.4 dec`**（`211.2 wall`） | **`197.4 dec`**（`182.3 wall`） | **`222.4 dec`**（`199.9 wall`） | 4/4 PASS |
| **4 路并发散文（`prose_4x`）** | 4×320 tok | **`175.0 dec`**（`162.3 wall`，单路 `43.6`） | — | — | 4/4 PASS |
| **4 路并发 JSON（`struct_4x`）** | 4×256 tok | **`348.1 dec`**（`320.8 wall`） | **`255.9 dec`**（`227.1 wall`） | **`316.8 dec`**（`292.0 wall`） | 4/4 PASS |

### 2. 高并发 Code & 真实 Pi Coding Agent 实测（`8×262K` 完全物理隔离）

**（a）纯 Code 多路并发（每路 512 tokens，`temp=0.0`）**

| 并发数 | 模式 | 聚合 Decode (`tok/s`) | 端到端聚合 Wall (`tok/s`) | 单路中位速度 (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2 路** | 关闭思考 | **`216.3`** | `205.0` | **`108.1`** | `0.17 s` |
| **4 路（甜点推荐）** | 关闭思考 | **`284.0`** | `258.2` | **`70.8`** | `0.28 s` |
| **6 路** | 关闭思考 | **`258.3`** | `245.3` | **`42.8`** | `0.40 s` |
| **8 路** | 关闭思考 | **`300.4`** | `272.5` | **`37.1`** | `0.49 s` |
| **4 / 6 / 8 路** | 开启思考 | **`212.8 / 223.6 / 246.1`** | `202.3 / 208.5 / 228.6` | **`53.4 / 36.1 / 30.5`** | `0.27–0.42 s` |
| **8 路结构化 JSON** | 关闭思考 (`256 tok`) | **`438.6`** | `393.9` | **`55.1`** | `0.36 s` |

**（b）真实 Pi Coding Agent 多轮并发（每路 ~26K 仓库上下文 + 6 个工具定义）**

Turn 1 冷启动工具调用全部命中（`4/4`、`6/6`、`8/8`）；Turn 2 命中 **`99.76%–99.77%`** GPU 前缀缓存并流式生成 512 tok 完整 C++20 补丁与单测：

| 并发 Agent 数 | 采样模式 | 前缀命中率 | TTFT p50 | 聚合 Decode (`tok/s`) | 单 Agent 中位速度 (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agent（甜点推荐）** | 贪心 / 关闭思考 | `99.76%` | **`0.31 s`** | **`283.4`** | **`71.5`** |
| **6 Agent** | 贪心 / 关闭思考 | `99.76%` | **`0.41 s`** | **`290.4`** | **`48.1`** |
| **8 Agent** | 贪心 / 关闭思考 | `99.76%` | **`0.54 s`** | **`322.2`** | **`40.1`** |
| **8 Agent（生产随机）** | `temp=0.6` / 开启思考 | `99.77%` | **`0.51 s`** | **`219.6`** | **`27.7`** |

### 3. 全长度冷 Prefill（`24K → 256K`）与 `2 × 146K` 双并发重上下文解码

**（a）单流全长度冷 Prefill + 长上下文解码（100% 无损 BF16 稀疏索引，`cached=0`）**

| 上下文长度 | 实测 Prompt | 冷 Prefill (`tok/s`) | 冷 TTFT | 关闭思考 Decode | 开启思考 Decode | 捞针校验（关/开思考） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,526 tok` | **`7,047.0 tok/s`**（开思考 **`7,569.6`**） | **`3.34 s`**（开思考 **`3.11 s`**） | **`83.5 tok/s`** | **`90.1 tok/s`** | 2/2 精确命中 |
| **`34K`** | `34,036 tok` | **`7,593.5 tok/s`** | **`4.48 s`** | **`95.3 tok/s`** | **`97.5 tok/s`** | 2/2 精确命中 |
| **`136K`** | `138,866 tok` | **`6,866.6 tok/s`** | **`20.22 s`** | **`84.5 tok/s`** | **`93.0 tok/s`** | 2/2 精确命中 |
| **`205K`** | `208,798 tok` | **`6,559.8 tok/s`** | **`31.83 s`** | **`79.1 tok/s`** | **`77.5 tok/s`** | 2/2 精确命中 |
| **`256K`** | `260,191 tok` | **`6,365.9 tok/s`** | **`40.87 s`** | **`79.4 tok/s`** | **`77.3 tok/s`** | 2/2 精确命中 |

*注：上表为含 HTTP / 分词 / IPC 的端到端实测（开启思考下 `24K` `7,569.6 tok/s / 3.11 s`、`34K` `7,430.6 / 4.58 s`、`136K` `6,787.9 / 20.46 s`、`205K` `6,514.2 / 32.05 s`、`256K` `6,342.7 / 41.02 s`，10/10 捞针全命中）。纯引擎 `--profile`（4K chunk）实测冷 Prefill 达 **`8,595 tok/s @ 24K`**、**`8,321 tok/s @ 128K`**、**`8,001 tok/s @ 256K`**（2K chunk 达 **`8,054 tok/s @ 24K`**）。*

**（b）`2 × 146K`（超 128K）100% 同步重叠双并发 Decode**

两路各自装入完全独立的 ~146K 仓库上下文（冷 Prefill **`6,868.6 / 6,817.1 tok/s`**，**`21.27 s / 21.51 s`**，较 `v0.3.0` 提速 **`+11.2%`**），再 100% 同步并发生成 512 tok：

| 场景 | Slot 0（`~146K` tok） | Slot 1（`~146K` tok） | 双路聚合 Decode | 表现说明 |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K 纯 Code**（关闭思考） | **`67.0 tok/s`** | **`106.5 tok/s`** | **`173.5 tok/s`**（均 `~86.8`/路） | 146K 重上下文下仍保持高吞吐并发 |
| **2 × 146K 长文/架构分析**（关闭思考） | **`40.1 tok/s`** | **`47.0 tok/s`** | **`87.0 tok/s`**（均 `~43.5`/路） | QSA Top-512 稀疏 + GDN $O(1)$ 状态 |

### 4. 硬件 Roofline 理论天花板与达标率（Decode + Prefill 全算子深度解剖 · 零精度损失）

> **达标率定义**：`硬件 Roofline 达标率 = 硬件物理理论下限耗时 / 引擎实测耗时 × 100%`（越接近 `100%` 表示越逼近芯片物理极限）。所有测算均基于本机 **NVIDIA DRIVE Thor-U（`p3960-0010`，`14 SMs @ 1.530 GHz`，`24 MiB L2`，`256-bit LPDDR5X-8533`）** 真实物理上限：
> - **内存带宽上限**：理论针脚 **`273.1 GB/s`**，实测连续只读峰值 **`266.0 GB/s`**（`265.7–268.4 GB/s`），`591` 个空 CUDA Graph 节点调度底噪 **`0.35 ms`**。
> - **Blackwell `sm_110a` 第 5 代 Tensor Core 稠密算力上限**（`14 SMs × 1.530 GHz`）：**BF16 `175.5 TFLOPS`**（算存比脊点 `660 FLOPs/Byte`）· **FP8 `351.0 TFLOPS`**（脊点 `1,319 FLOPs/Byte`）· **NVFP4 `701.9 TFLOPS`**（脊点 **`2,639 FLOPs/Byte`**；2:4 稀疏标称 `1,403.8 TFLOPS`）。

#### （a）纯解码 Decode 硬件带宽 Roofline 与达标率（`--no-dflash`，26L LoRA，`pos=2K`）

通过 **原生 256-bit `ld/st.global.v8.u32`、0-ULP GDN `M=4` 状态延迟写回、HC4 单波次融合（`48/66 regs`）、MoE S1 Tensor Core MMA + 336-CTA 动态队列、PLE 5→2 融合与 28-CTA 并行 argmax**，纯解码在**零精度损失**前提下已全面顶死 LPDDR5X 硬件物理带宽墙：

| 负载场景（CUDA Graph / Eager） | 每步必读流量（含 `gdn_M=4`） | 物理传输底线（`266 GB/s` / 含 Graph 底噪） | 实测耗时与速度 | 有效等效带宽 | **硬件 Roofline 达标率**（相对实测极限 / 纯针脚 `273.1 GB/s`） | 状态结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LM Head 单独（FP8 `248K×2K`）** | `0.509 GB` | `1.91 ms`（针脚 `1.86 ms`） | **`1.93 ms`** | **`263.7 GB/s`** | **`99.0%`**（针脚 `96.4%`） | **已顶死物理墙** |
| **单流 `B=1`（CUDA Graph）** | `~3.01 GB` | `11.32 ms`（`+0.35ms` Graph = **`11.67 ms`**） | **`12.87 ms`**（`77.7 tok/s`，Phase 0 `12.68 ms`） | **`233.9 GB/s`**（Ph0 `237.4`） | **`90.7%`**（Ph0 **`92.0%`** · 针脚 `85.6% / 86.9%`） | **逼近物理极限** |
| **投机验证 `VERIFY_T8`（`1×8`）** | `~5.46 GB` | `20.53 ms`（针脚 `19.99 ms`） | **`21.74 ms`**（`368 tok/s`） | **`251.1 GB/s`** | **`94.4%`**（针脚 `92.0%`） | **已顶死物理墙** |
| **4 路并发 `B=4`（CUDA Graph）** | `~4.70 GB`（~28 活跃专家） | `17.67 ms`（`+0.35ms` Graph = **`18.02 ms`**） | **`18.10 ms`**（`221.0 agg`，单路 `55.3`） | **`259.7 GB/s`** | **`97.6%`**（含 Graph **`99.6%`** · 针脚 `95.1%`） | **已顶死物理墙** |
| **8 路并发 `B=8`（CUDA Graph）** | `~6.25 GB`（~44 活跃专家，含 L2 复用） | `~22.0–22.8 ms`（含 Graph 底噪） | **`23.31 ms`**（`343.3 agg`，单路 `42.9`） | **`~260+ GB/s`** | **`~95%–98%`** | **已顶死物理墙**；更高体验由 DFlash2 摊薄实现 |

#### （b）Prefill 全算子硬件 Roofline 与达标率（`--profile`，`8×262K`，26L LoRA，`v0.5.0`）

由于 Thor-U 的 NVFP4 算存比脊点高达 **`2,639 FLOPs/Byte`**，即便在 `T=4096` 大块 Prefill 下，40 层 256 个 NVFP4 专家仅读一遍权重就需 **`18.29 GB / 266 GB/s = 68.7 ms`**（纯 NVFP4 Tensor Core 计算仅 `14.7 ms`），Prefill 整体仍呈**重度访存带宽受限**特征。下表列出按严格零溢出物理底线计算的 `v0.5.0` 逐模块达标率：

| Prefill 模块 / 整机阶段 | 瓶颈属性 | 实测耗时（`--profile`） | 严格物理理论底线（`266 GB/s` / 稠密 TC） | **硬件 Roofline 达标率** | 现状与优化进展 |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head**（末 token FP8） | 内存带宽 | **`1.97 ms`** | `1.91 ms` | **`97.0%`** | **已顶死物理墙** |
| **PLE**（Layer-1 扩张卷积 + 门控） | 内存带宽 | **`3.32 ms`**（2K `1.62 ms`） | `~2.15 ms` | **`64.8%`** | 消除 `128 MiB` `scratch_gated` 往返 + 2D 并行 256-bit `v8`（`-30.4%`） |
| **MoE40（`T=2048`，Mode 9）** | 内存带宽（`18.29 GB` 权重 + `4.1 GB` 激活） | **`89.57–90.15 ms`** | `84.2 ms`（纯权重 `68.7 ms`，计算仅 `7.3 ms`） | **`93.8%`** | **已顶死物理墙**（2D TMA `tcgen05` + L2 热块 gather + `th=160`） |
| **MoE40（`T=4096`，Mode 9）** | 内存带宽（权重 + 激活 + 大专家 `gu_buf`） | **`147.28–147.55 ms`** | `99.7 ms`（零溢出理想）/ `~114 ms`（分块 GEMM） | **`67.6%`**（工程 **`~77%`**） | 2D TMA `gu_tma_mp4/mp2` + `dn_tma_mp4` + `combine_v8` 再省 `~2.0 ms` |
| **Dense FP8 大投影**（如 `qkv_4k` / `out_2k`） | 计算/写回脊点 | **`23.89 / 5.44 ms`** | `~15.7 / 3.9 ms`（纯算力） | **`65.6%–72.0%`**（脊点 `~90%+`） | 启动期 FP8/BF16 自动选优 + 全链路 256-bit `v8` 量化/列缩放/反量化 |
| **HC4 ×80（`T=4096`，单波 v3）** | 内存带宽（`hyper [4K, 8192] BF16 = 67 MiB`） | **`123.50–123.57 ms`** | `55.0 ms`（单趟理想）/ `95.4 ms`（双趟模型） | **`44.5%`**（双趟 **`77.2%`**） | 14-SM 双缓冲 TMEM + 256-bit `v8` 写回 + 前置 4 路异步读（累省 `12.2 ms`） |
| **GDN30（`T=4096`，单波 Chunk-64）** | L2/访存 + 串行跨块递归 | **`132.81–132.84 ms`** | `46.2 ms`（FP8 投影 `23.5 ms` + WY 流 `22.7 ms`） | **`34.8%`**（投影 `~62%`） | 67 行 `v8_cs` 融合预处理 + 堆叠 `W=Tk@K` + 32 quarter-warp `v8` unpack（累省 `27.4 ms`） |
| **QSA10（`T=4096`，`24K → 256K`）** | Union KV 读 + 100% 精确 BF16 索引排序 | **`66.86 → 102.56 ms`** | `22.1 → 36.3 ms`（理想 Top-2048 + 索引 GEMM） | **`33.1% → 35.4%`**（Union 修正 **`~82%–88%`**） | 4× 零 SMEM `v8` 预处理 + 精确 512 种子索引 + 零重写 `min_key`（256K 较 `v0.3.0` 狂省 **`67.4 ms`**） |
| **整机 `PREFILL_24K`（`T=2048`）** | 综合 | **`254.28 ms`（`8,054 tok/s`）** | `152.4 ms`（`13,438 tok/s`）· 双趟 `172.6 ms` | **`59.9%`**（双趟 **`67.9%`**） | 较 `v0.4.0` **`-10.1 ms`**、较 `v0.3.0` **`+13.6%`**，2K 首次破 **`8K`** |
| **整机 `PREFILL_4K_24K`（`T=4096`）** | 综合 | **`476.55 ms`（`8,595 tok/s`）** | `228.9 ms`（`17,894 tok/s`）· 双趟 `269.3 ms` | **`48.0%`**（双趟 **`56.5%`**） | 较 `v0.4.0` **`-19.7 ms`**、较 `v0.3.0` **`+15.3%`**，逼近 `8.6K tok/s` |
| **整机 `PREFILL_4K_128K`（`T=4096`）** | 综合 | **`492.23 ms`（`8,321 tok/s`）** | `235.3 ms`（`17,408 tok/s`）· 双趟 `275.7 ms` | **`47.8%`**（双趟 **`56.0%`**） | 较 `v0.4.0` **`-18.4 ms`**、较 `v0.3.0` **`+17.5%`**，128K 站稳 `8.3K+` |
| **整机 `PREFILL_4K_256K`（`T=4096`）** | 综合 | **`511.94 ms`（`8,001 tok/s`）** | `243.1 ms`（`16,849 tok/s`）· 双趟 `283.5 ms` | **`47.5%`**（双趟 **`55.4%`**） | 较 `v0.4.0` **`-18.2 ms`**、较 `v0.3.0` **`+22.2%`**，**256K 满上下文破 `8K`** |

#### （c）本轮 `v0.5.0`（Prefill Wave-5）核心优化总览（严格遵守：在 NVFP4 基础上一点精度都不能降）

1. **QSA10 全套零 SMEM 256-bit `v8` 预处理 + 精确 Top-512 首轮种子剪枝（`-11.86 / -12.02 / -11.57 ms @ 4K`）**：重写 4 个 Prefill 预处理 kernel（`k_qsa_q_norm_rope_v8`、`k_qsa_kv_norm_rope_store_v8`、`k_qsa_idx_q_norm_rope_v8`、`k_qsa_idx_k_compress_prefill_v8`）为零共享内存、零同步、0 spill 的 256-bit 向量化；利用并列按最小 `g_abs` 截断的数学性质将首轮窗口收紧至 `kQsaIdxTc05FirstG=512`，并在 `k_qsa_idx_compact_run` 新增零重写 `min_key` Fast Path 3（100% 逐位精确 Top-512）。
2. **GDN30 67 行 256-bit `v8_cs` 融合卷积预处理 + 堆叠 `W = Tk_pair @ K` + 32 Quarter-Warp `v8` Unpack（`-3.15 ms @ 4K`）**：`k_gdn_conv_prep_fused_v3`（0 spill）彻底省去 `buf_K_beta_g` 写回；`k_gdn_chunk64_kkqk_solve_fused<true>` 堆叠发射 `W` 投影；`k_gdn_chunk64_unpack_32w_v8` 实现每 CTA 32 组四分之一 warp 256-bit 写回。
3. **MoE40 2D TMA `tcgen05` NVFP4 核 + L2 热块 Gather + Mode 9 阈值调优（`-2.0 ms @ 4K` / `-1.9 ms @ 2K`，`rel_l2=0`）**：新增 3 个 0-spill 2D TMA 异步加载 `tcgen05` NVFP4 分组核（`gu_tma_mp4`、`gu_tma_mp2`、`dn_tma_mp4`），叠加 L2 驻留分块 gather（`k_moe_gather_chunk_nvfp4_v8`）、Mode 9 混合阈值 `80→160` 与 `k_moe_gather_combine_shared_v8`（2K MoE 达 **`93.8%`** 物理带宽）。
4. **PLE 消除 `128 MiB` 中间态往返 + 2D 并行 256-bit `v8` 扩张卷积（`-1.45 ms @ 4K`，`-30.4%`）**：`k_ple_gate_and_norm_v8` 仅输出 `64 KiB` `gate_sig` 并复用寄存器 `V[t]`，省去 `64 MiB` 写 + `64 MiB` 读；`k_ple_dilated_conv_add_v8` 以 3 相位模-3 寄存器滑窗 + `16 KiB` 零 bank 冲突 SMEM 彻底替换原 4096 步标量串行循环（0 spill）。
5. **Dense FP8 全链路 256-bit `v8` 辅助核 + HC4 异步加载前置（`-0.51 ms` HC4 + 跨桶提速）**：`k_amax_bf16_v8`、`k_bf16_to_fp8_v8`（16B `uint4` 写）、`k_apply_col_scale_bf16_v8`、`k_dequant_fp8_to_bf16_v8` 全面升级 256-bit 访存；保留 `v0.4.0` 零依赖 Prometheus `/metrics` 与自包含离线 CUDA 13 + `cuBLAS 13.11` 运行时（Release `v0.5.0`）。

### 5. 原生 Qwen4-VL 多模态视觉实测（100% 无损 BF16 27L ViT）

引擎默认直接加载原始 Safetensors 中的 **27 层 BF16 Vision Transformer + 2×2 Spatial Merger**（仅占 **`851.8 MiB`** 显存，可通过 `--no-vision` 关闭），支持 3D 交错 M-RoPE、OpenAI `image_url`（base64/data URI）与 Anthropic `image` block 原生接口；视觉注意力采用 **Q-tiled cuBLAS BF16 Tensor Core**（大图较标量注意力提速 **`6.6×–7.1×`**）：

| 测试图片（线上 `8×262K` + DFlash2 + LoRA，关闭思考 `t=0`） | 视觉 + 文本总 Token | 端到端首字 TTFT（含 ViT 编码） | 后续流式 Decode | 识别验收 |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`**（高分横幅） | `1,883 tok` | **`3.11 s`** | **`134.4 tok/s`** | 精准识别文字与指标 |
| **`assets/benchmarks.png`**（高分多图仪表盘） | `3,721 tok` | **`12.95 s`** | **`143.6 tok/s`** | 精准读取全部图表数据 |

### 6. 开源标准质量评测与零妥协精度验收

| 评测 / 校验项目 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval 全套 164 题实跑单测**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`154 / 164 = 93.90% Pass@1`**，单流均速 **`216.4 tok/s`** |
| **GSM8K 100 题数学推理**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`97 / 100 = 97.0% Exact Match`**，单流均速 **`170.2 tok/s`** |
| **QSA 稀疏索引 Top-512 召回率**（无条件纯 BF16，零有损近似） | **`100.00%`（512/512）**；`tcgen05` Flash-Sparse-4 V4 全 FP32 TMEM 累加（`max_err = 0.00073`） |
| **`--test-kernels`**（63 项 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 项视觉 ViT 单测） | **63/63 全过**（`env -i` 零环境变量验证：`moe_tcgen05_nvfp4 rel_l2=0, max_err=0`、`qsa_indexer_tiled` 100% 位级精确） |
| **`--test-parity`**（贪心 DFlash2 开 vs 关）与 **`--test-batch4`**（`blk=8`） | **100% 位级一致**（11/11 单流一致、4/4 并发槽位与单流逐位一致；GDN `M=4` 与 `M=1` 0-ULP 逐位一致） |
| **`--test-prefix-cache`**（7 项跨槽 D2D 克隆与三级驱逐保护） | **7/7 全过**，`max_logit_diff = 0.000000`，`cos = 1.00000000` |
| **20.9K 多轮前缀缓存 TTFT** | 直连 **`2.714 s → 0.097 s`（`27.9×`）** |
| **Claude Code 多小时真实编程负载**（`112K–173K` 长上下文，300+ 轮） | 缓存命中率 **`96.8%–99.2%`** · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM 报错 |

---

## Thor HugePages 内存页配置挡位（DRIVE OS 必看）

在 NVIDIA DRIVE OS RT 内核（`58.68 GiB` 可用统一内存，`2 MiB` 标准 HugePage）上，`nvmap_page_pool` 分配显存后不会主动归还主机内存。**运行前必须通过 `vm.nr_hugepages` 划定 GPU 显存上限**：

| 挡位场景 | 并发 × 上下文 | 推荐 `vm.nr_hugepages` | GPU 分区大小（`2 MiB/页`） | 引擎 GPU 占用（权重+FP8 DFlash2+KV） | GPU 余量 | 推荐 `PICO_PLE_CACHE_MB` | 主机 `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **轻量单路** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.6 GiB` | `~8.4 GiB` | `2048`（默认） | `~23 GiB` |
| **默认推荐（甜点首选）** | **`4 × 262,144`**（`1.05M` 总位置） | **`21760`** | **`42.50 GiB`** | **`~32.85 GiB`**（`2 Tip + 4 Anchor`） | **`~7.8 GiB`** | `2048`（默认） | **`~13.0 GiB`** |
| **满载高并发（2M+ 上下文）** | **`8 × 262,144`**（`2.10M` 总位置） | **`24576`** | **`48.00 GiB`** | **`~46.11 GiB`**（含 852 MiB 视觉，`1 Tip + 1 Anchor`） | **`1.89 GiB`**（关视觉 `2.81 GiB`） | **`1024`**（强烈建议） | **`~5.7 GiB`** |

```bash
# 一键应用 HugePages（默认 4×262K 填 21760；8×262K 填 24576）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## 手动部署指南（NVIDIA DRIVE Thor · 支持原厂 CUDA 12.x 车机开箱直跑）

> 完整自动化部署清单也可直接查看 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)。

### 1. 一键安装自包含 CUDA 13 + `cuBLAS 13.11` 运行时与依赖

- **硬件**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，64 GiB 统一内存，原厂 DRIVE OS 内核即可，**无需升级系统 CUDA 驱动**）
- **零编译直跑**：Release `v0.5.0` 提供自包含用户态运行包 `pico-thor-cuda13-runtime-v0.5.0.tar.gz`（`~627 MiB`，含 CUDA 13.2 `compat` + `cuBLAS 13.11.0.59` + `libcudart.so.13` + 预编译 `sm_110a` 二进制 `pico-qwen4`），纯新车机**连 `nvcc` 和 `g++` 都不需要**。
- **Python**：纯文本仅需 `tiktoken`，启用图片多模态输入需 `Pillow` 与 `numpy`（零 PyTorch / 零 `transformers`）。

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# 拉取 Release v0.5.0 离线 CUDA 13 + cuBLAS 13.11 运行时与预编译二进制（自动校验 SHA256）
./scripts/setup_cuda13_thor.sh
# 可选：若机器上有 g++ 且需要从源码重新编译，加 --with-toolkit（额外拉取 73 MiB 离线 nvcc 13.2）
# ./scripts/setup_cuda13_thor.sh --with-toolkit

pip install -r requirements.txt
```

*（如处离线/内网车机环境，可先下载 Release `v0.5.0` 的压缩包和 `SHA256SUMS.txt` 后执行 `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`；国内拉取加速可设 `PICO_GH_MIRROR="https://gh-proxy.com/"`。）*

### 2. 下载原始 HF Safetensors 权重（零格式转换）

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 可选：秩-2 正交消融 LoRA（仅占 416 KiB 显存，通过 PICO_LORA_DIR 开关）
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 3. 自测验收与一键启动 systemd 服务

得益于二进制内置的相对 `RPATH`（`$ORIGIN/../cuda13/...`）以及 `serve-qwen4.sh` 自动探测 `./cuda13/`，**无需手动设置 `LD_LIBRARY_PATH`**：

```bash
# （仅当加了 --with-toolkit 想从源码重编时执行）
# make -j$(nproc)

# 63 项内核自测（含 Mode 9 Grouped NVFP4 与 5 项视觉 ViT 单测）+ DFlash2 100% 贪心逐位一致验证
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# 配置 HugePages 并一键安装为 systemd 生产常驻服务（默认 4×262K 甜点档位）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*（切换 `8×262K` 时使用 `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`；自定义 Python 或外部库路径时追加 `PICO_PYTHON`、`PICO_EXTRA_PATH`、`PICO_EXTRA_LD_LIBRARY_PATH`。）*

### 4. API 调用（OpenAI & Claude Code 原生兼容）

```bash
# 健康检查与 Prometheus 指标统计（默认同时输出原生 pico_qwen4_* 与 vllm:* 兼容指标）
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics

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
- **cuBLAS 13.11 Grouped NVFP4 混合 MoE（Mode 9）+ 2D TMA `tcgen05` + 启动期自动选优（`src/kernels/moe_nvfp4.cu`, `dense.cu`）**：运行时探测 `cublasLtGetVersion() >= 130400`，自动启用 **Mode 9**（2D TMA 8 级 `164–177 KiB` SMEM 原生 `sm_110a` 分组 `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` 处理小专家并与 shared expert 重叠 + L2 热块 gather + `cuBLAS 13.11` 分块 Grouped NVFP4 GEMM 零同步处理大专家，`th=160` + `combine_v8`），旧版 CUDA 13.2 下零修改回退 Mode 5；启动期一次性完成 FP8 与 BF16 `cublasLt` 启发式实测选优。
- **原生多模态视觉编码器（`src/kernels/vision.{cuh,cu}`, `server.py`）**：27 层 BF16 ViT + 2×2 Spatial Merger + 3D 交错 M-RoPE + Q-tiled cuBLAS BF16 Tensor Core 视觉注意力（大图提速 `6.6×–7.1×`），支持 `VREQ` 零拷贝视觉 IPC 与 OpenAI/Anthropic 图片接口。
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4（`src/kernels/qsa.cu`）**：全 FP32 TMEM 累加、零哈希零排序直接 Union 构建、无条件 100% 位级精确 BF16 262K 稀疏索引；Prefill 全套零 SMEM 256-bit `v8` 预处理 + 10-warp 三级流水 TMA `tcgen05` 精确 BF16 索引核（精确 512 种子 + 零重写 `min_key` Fast Path 3 + 单趟 `keep_mask` 精确压缩，256K 较 `v0.3.0` 狂省 `67.4 ms`），260K 解码采用 256-bit `v8` MMA 评分核与无分歧基数 Top-512 选择器。
- **14-SM 单波双缓冲 TMEM HC4 + 2D 并行 `v8` PLE & 融合解码（`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`）**：`k_hc4_up_mix_tcgen05_v3` 将 512 列 TMEM 拆为 2×256 列乒乓缓冲实现 MMA 与尾处理 100% 重叠 + XOR 转置 256-bit `v8` 直写（0 spill）；PLE 消除 `128 MiB` `scratch_gated` 往返并以 2D 并行 256-bit `v8` 扩张卷积替换 4096 步串行循环；全链路 FP8 辅助核 256-bit `v8` 化；Decode/Verify（`T=1..64`）单 CTA 融合路由、`S1` Tensor Core MMA、`336-CTA` 动态专家队列、HC4 单波次调度（`48/66 regs`）、PLE 5→2 融合与 28-CTA 并行 argmax。
- **用户态 2-Way PLE 缓存 + 真异步 Layer-0 重叠预取（`src/safetensors.cpp`, `src/engine.cu`）**：Layer-1 巨型 PLE n-gram 表通过 `O_DIRECT` + 4 KiB 页合并回填实现 **0 显存占用**，与 GPU Layer-0 并行隐藏 NVMe I/O。
- **精确 FP32 GDN（0-ULP `M=4` 延迟写回 & 14-SM 单波 `tcgen05` Chunk-64）& 生产级连续批处理守护进程（`src/kernels/gdn.cu`, `src/main.cu`, `server.py`, `metrics.py`）**：FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` 状态延迟写回 + 67 行 256-bit `v8_cs` 融合卷积预处理 + 堆叠 `W=Tk@K` + 14-SM 单波 2.5-head 持久 `tcgen05` 跨块核（`512/512` TMEM、`20 MiB` 工作集常驻 L2）+ 32 quarter-warp `v8` unpack；`B=1..8` 全槽位静态拆分 CUDA Graph、自适应 DFlash2 步长、GPU 精确 Radix Top-K 采样、跨槽 D2D 前缀克隆 + 三级驱逐保护、`BREQ`/`VREQ` 二进制 IPC、零依赖 Prometheus `/metrics` 与秒级断连取消。

---

## 仓库目录

```text
pico-thor-qwen4/
├── assets/
│   ├── banner.png                 # 项目主视觉头图
│   ├── benchmarks.png             # 实测速度全景图表（中文）
│   └── benchmarks-en.png          # 实测速度全景图表（English）
├── DEPLOY_AGENT.md                # Coding Agent 一句话自动部署操作手册
├── Makefile                       # sm_110a 构建配置（自动探测 ./cuda13/ 与相对 RPATH）
├── src/
│   ├── common.cuh                 # Qwen4-35B-A3B & DFlash2 常量、sm_110a PTX 工具函数
│   ├── safetensors.{hpp,cpp}      # HF safetensors 直读索引 + O_DIRECT 2-way PLE 缓存
│   ├── weights.{cuh,cu}           # 异步权重加载 + 动态 FP8/NVFP4 缩放重排 + 正交 LoRA
│   ├── engine.{cuh,cu}            # 静态 CUDA Graph、跨槽前缀缓存、连续批处理、63 项自测
│   ├── main.cu                    # CLI、--bench、--profile、自测与 BREQ/VREQ Unix IPC 守护进程
│   └── kernels/
│       ├── dense.{cuh,cu}         # 256-bit v8 FP8 GEMV、inline MMA、cuBLAS 13.11 Grouped NVFP4、FP8 启动自动选优、28-CTA argmax
│       ├── hc4.{cuh,cu}           # 4-stream Hyper-Connection 单波次融合核 + 秩-2 正交投影
│       ├── ple.{cuh,cu}           # Layer-1 Per-Layer N-gram Embedding + 5→2 融合空洞卷积
│       ├── gdn.{cuh,cu}           # Gated DeltaNet：0-ULP M=4 延迟写回、FP32 WY-8、持久 Chunk-64 Prefill
│       ├── qsa.{cuh,cu}           # Blackwell tcgen05 Flash-Sparse-4 V4 + 100% 精确 BF16 262K 索引器
│       ├── moe_nvfp4.{cuh,cu}     # 256E top-8 NVFP4 MoE（Mode 9 混合 Grouped NVFP4 + S1 MMA + 336-CTA 动态队列）
│       ├── dflash2.{cuh,cu}       # 5 层 FP8 DFlash2 草稿器 + Split-14 注意力 + CandidateSelector
│       └── vision.{cuh,cu}        # 27 层 BF16 Qwen4-VL ViT + 2×2 Merger + Q-tiled cuBLAS Tensor Core 注意力 + 3D M-RoPE
├── server.py                      # OpenAI（Chat/Responses）& Anthropic 异步 HTTP 服务（含 /health、/metrics）
├── metrics.py                     # 零依赖 Prometheus /metrics 指标采集器（pico_qwen4_* + vllm:* 兼容）
├── vision_preprocess.py           # 零 PyTorch 图像预处理（smart_resize + BF16 patchify）
├── serve-qwen4.sh                 # 双进程看护脚本（自动探测 ./cuda13/，wait -n）
├── ensure_hugepages.sh            # Thor HugePages 内存页与 journald 上限启动守卫
├── install_service.sh             # 幂等 systemd 生产服务安装脚本
├── scripts/
│   ├── setup_cuda13_thor.sh       # Release v0.5.0 离线 CUDA 13 + cuBLAS 13.11 运行时一键安装脚本
│   └── thor_bench.py              # 标准化端到端 HTTP 流式测速脚本
├── tests/
│   └── test_metrics.py            # /metrics 本地纯单测与 mock IPC 集成测试
└── requirements.txt               # tiktoken>=0.7.0
```

---

## 持续优化与规划（Roadmap / TODO）

- [ ] **调研 [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**（原生 MTP 锚定首 token + DFlash2 协同草稿）：已确认板端 `Qwen4-35B-A3B-NVFP4` 自带完整 `mtp.*` 权重，后续评估其对接受长度与端到端速度的增益。
- [ ] **调研 DFlash2 + DDTree 紧凑树式验证**（Issue `#3`）：评估面向 Thor GDN/MoE 带宽特点的紧凑分支验证收益。
- [ ] **调研 [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**（潜在空间循环深度推理适配器）：评估其对推理质量与延迟的权衡。
- [ ] **`4 × 262K` / `8 × 262K` 高并发长稳压测与多槽动态调度进一步打磨**。

---

## 致谢（Acknowledgements）

- 特别致谢 **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)**！本项目正是参考 `pico-dgx-ds4` 的纯 CUDA / 零框架设计理念与工程架构，针对 NVIDIA DRIVE Thor（Blackwell `sm_110a`）与 Qwen4-35B-A3B 深度定制打造出来的。
- 感谢 [`RadixArk`](https://huggingface.co/RadixArk) 发布的 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-Dflash2` 开源权重，以及 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 提供的可选正交消融 LoRA。

---

## 开源协议

[MIT](LICENSE)
