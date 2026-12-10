![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="DEPLOY_AGENT.md">Agent 自动部署文档</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.6.0">Release v0.6.0</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，零 PyTorch / 零 `transformers`，直接加载原始 Hugging Face Safetensors 权重运行 **`Qwen4-35B-A3B-NVFP4` + `FP8 DFlash2` + 原生无损 BF16 27L 视觉编码器**（100% 零妥协无损 BF16 稀疏索引，严格遵循 NVFP4 基础上零精度损失原则，最高 **`8 × 262K`** 静态全预分配并发，生产推荐 **`4 × 262K`** 甜点档位）。

**`Prefill Wave-6` 最新突破（全上下文 24K → 256K 端到端 HTTP 冷 Prefill 全面破 8,000+ tok/s）**：
- **20K 动态分块 + 全链路 L2 持久化驻留 + 硬件级算子融合 + 显存工作区零拷贝复用**：严格遵守 **在 NVFP4 基础上一点精度都不能降**（`63/63 --test-kernels`、`--test-parity`、`--test-batch4` 4/4 100% 逐位一致、`--test-prefix-cache` 7/7 `max_logit_diff=0.00000` 全在 `env -i` 零环境变量 + `CUDA_LAUNCH_BLOCKING=1` 下通过），将**端到端在线 HTTP 冷 Prefill**（含分词 / HTTP / IPC / 首字采样，10/10 捞针全中）直接拉升至全档位 **`8,000+ tok/s`**——**`8,883.8 tok/s @ 24K`（`2.65 s`）**、**`8,829.5 tok/s @ 34K`（`3.86 s`）**、**`8,454.5 tok/s @ 136K`（`16.43 s`）**、**`8,265.6 tok/s @ 205K`（`25.26 s`）**、**`8,082.5 tok/s @ 256K`（`32.19 s`，较 `v0.5.0` 的 `40.87 s` 狂提 `+27.0%` / 省 `8.68 s`）**！纯引擎 `--profile`（20K 默认分块）实测达 **`9,539 tok/s @ 24K`**、**`9,145 tok/s @ 128K`**、**`8,713 tok/s @ 256K`**（纯引擎真实 `260,280`-token 冷启动 **`8,015.1 tok/s` / `32.47 s`**）；`2×146K` 冷装载提速至 **`8,478 tok/s`（`17.23 s`）**、双路 Code **`181.5 agg`**，8 路 Pi Agent **`329.0 agg`（单路 `41.1 tok/s`）**，Decode 零回退。
- **纯 C++20 单二进制 HTTP/SSE 服务 + 内置纯 GPU Web 面板 & 一键测速（零 `server.py` / 零 Python 运行时依赖）**：单进程 `build/pico-qwen4 --serve-http` 直接内置完整 OpenAI（Chat / Completions / Responses）与 Anthropic（Messages / `count_tokens`）API、SGLang 运维端点（`/health_generate`、`/get_model_info`、`/tokenize`、`/flush_cache`）、原生 C++20 Qwen4 BPE 分词器（较 Python `tiktoken` 提速 **`23×`**，100% 逐 token 一致）、纯 C++ 视觉预处理（与 Pillow/numpy `cos=1.0000000`，提速 **`2.2–3×`**）及零依赖 Prometheus `/metrics`（原生 `pico_qwen4_*` + `vllm:*` 兼容）；同时直接提供 `/` **纯 GPU 统一内存实时监控面板**、`/api-monitor` **请求抓包视图**与内置 **Decode（`×1`～`×16`）/ Prefill（`4K`～`256K`）一键测速台**（深度改造自 MIT 项目 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)，详见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)）。
- **自包含离线 CUDA 13 + `cuBLAS 13.11` 运行时（GitHub Release `v0.6.0`）**：哪怕在**纯新原厂 CUDA 12.x DRIVE OS Thor 车机**（无 CUDA 13 / `nvcc` / `g++` / Python）上，运行 `./scripts/setup_cuda13_thor.sh` 即可用户态免刷机拉取 CUDA 13.2 前向兼容层 + `cuBLAS 13.11.0.59` + 预编译 `v0.6.0` 单二进制 `pico-qwen4`，零编译、零 Python 开箱直跑（源码重编可加 `--with-toolkit`）。

---

## 一句话自动部署（复制发给你的 Coding Agent）

在任意 NVIDIA DRIVE Thor 机器（含纯新原厂 CUDA 12.x 车机）上，直接复制下面这一句话发给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会自动拉取完整操作手册 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)，从 Release `v0.6.0` 获取离线 CUDA 13 + `cuBLAS 13.11` 运行时与预编译纯 C++ 单二进制（零编译、零 Python），一步完成分区清理防护、HugePages 配置、权重下载、零损校验、systemd 上线与内置 Web 速度展示/测速页验收：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md 的步骤，在这台 NVIDIA DRIVE Thor 上自动部署并验收 pico-thor-qwen4：从 GitHub Release v0.6.0 拉取离线 CUDA 13 + cuBLAS 13.11 运行时与预编译纯 C++ 单二进制（免刷机、无需改系统驱动、零 Python 运行依赖），默认按 4×262K 甜点档位部署（如我指定 6×262K 或 8×262K 再按对应路数配置），上线后一并验证内置 Web 实时速度展示与一键测速页（http://<本机IP>:8000/）及请求抓包页（/api-monitor），最后把 API 地址、Web 面板地址和实测速度汇报给我。
```

### 内置 Web 实时速度展示页 & 一键测速台（开箱自带，零前端构建）

启动服务后，浏览器直接打开 **`http://<thor-ip>:8000/`** 即可使用内置中文/英文控制台（与 API 共用 8000 端口，零额外进程）：
- **实时速度展示页（`/`）**：大字实时展示 **Decode（解码）与 Prefill（预填充）tok/s 速度及 60 秒趋势曲线**、纯 **GPU 统一内存构成**（模型权重 / KV 缓存 / 工作区 / 空闲）、GPU 频率/负载/温度、各并发槽位（Slots）进度与前缀缓存命中率、实时服务日志。
- **一键测速台（顶栏「测速 / Benchmark」按钮或快捷键 `B`）**：浏览器内直接一键跑 **Decode 并发压测**（默认 `×1 / ×2 / ×4 / ×8`，支持 `×1`～`×16`、16 组独立代码任务防缓存作弊、直出聚合/单路 tok/s、TTFT 与 DFlash2 AL）以及 **Prefill 冷启动压测**（`4K`～`256K` 及自定义长度，自动清缓存并精准校准长度），支持一键复制测速汇总与本地历史记录。
- **实时对话/工具调用抓包页（`/api-monitor`）**：实时查看每条请求的输入、思考过程、回复内容、工具调用参数与耗时统计。

---

## 实测速度一览（NVIDIA DRIVE Thor · Prefill Wave-6 · 20K 分块 + L2 持久化 + 硬件融合 · 100% 无损默认配置）

![pico-thor-qwen4 benchmark overview](assets/benchmarks.png)

> **关于生产档位甜点（`4×262K` vs `8×262K`）**：下表均在最严苛的满配 **`8×262K` + FP8 DFlash2 + 26L LoRA + 27L BF16 视觉** 线上服务下实测。实测可见 **4 路是最佳甜点**：4 路聚合吞吐已达 **`278.7–285.5 tok/s`** 且单路体验高达 **`69.6–71.5 tok/s`**，同时保留 `~5.6 GiB`（42.5G 档）或 `11.11 GiB`（48G 档）GPU 余量；继续升到 8 路总吞吐升至 `288–329 tok/s`，单路体验 `34.5–41.1 tok/s`。

### 1. 单流与 4 路并发解码（全采样模式实测，默认 FP8 DFlash2 + LoRA + 原生视觉）

| 测试场景 | 输出长度 | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0, top_k=20, top_p=0.95`） | 校验 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 Code（`code_1x`）** | 320 tok | **`165.0 tok/s`** | **`157.3 tok/s`** | **`141.0 tok/s`** | PASS |
| **单流散文（`prose_1x`）** | 320 tok | **`74.0 tok/s`** | **`90.6 tok/s`** | **`74.9 tok/s`** | PASS |
| **单流 JSON（`struct_1x`）** | 320 tok | **`200.4 tok/s`** | **`177.3 tok/s`** | **`210.8 tok/s`** | PASS |
| **4 路并发 Code（`code_4x`）** | 4×512 / 4×256 | **`222.9 dec`**（`211.4 wall`） | **`199.2 dec`**（`186.6 wall`） | **`222.5 dec`**（`206.2 wall`） | 4/4 PASS |
| **4 路并发散文（`prose_4x`）** | 4×320 tok | **`180.0 dec`**（`167.0 wall`，单路 `44.6`） | — | — | 4/4 PASS |
| **4 路并发 JSON（`struct_4x`）** | 4×256 tok | **`338.8 dec`**（`308.9 wall`） | **`273.5 dec`**（`258.0 wall`） | **`322.0 dec`**（`298.1 wall`） | 4/4 PASS |

### 2. 高并发 Code & 真实 Pi Coding Agent 实测（`8×262K` 完全物理隔离）

**（a）纯 Code 多路并发（每路 512 tokens，`temp=0.0`）**

| 并发数 | 模式 | 聚合 Decode (`tok/s`) | 端到端聚合 Wall (`tok/s`) | 单路中位速度 (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2 路** | 关闭思考 | **`225.7`** | `207.0` | **`112.8`** | `0.17 s` |
| **4 路（甜点推荐）** | 关闭思考 | **`278.7`** | `254.5` | **`69.6`** | `0.27 s` |
| **6 路** | 关闭思考 | **`265.3`** | `240.6` | **`44.2`** | `0.40 s` |
| **8 路** | 关闭思考 | **`287.7`** | `257.3` | **`34.5`** | `0.49 s` |
| **4 / 6 / 8 路** | 开启思考 | **`225.6 / 226.0 / 248.2`** | `209.7 / 214.0 / 234.2` | **`56.4 / 37.3 / 30.7`** | `0.27–0.45 s` |
| **8 路结构化 JSON** | 关闭思考 (`256 tok`) | **`438.6`** | `397.8` | **`55.1`** | `0.34 s` |

**（b）真实 Pi Coding Agent 多轮并发（每路 ~26K 仓库上下文 + 6 个工具定义）**

Turn 1 冷启动工具调用全部命中（`4/4`、`6/6`、`8/8`）；Turn 2 命中 **`99.76%–99.77%`** GPU 前缀缓存并流式生成 512 tok 完整 C++20 补丁与单测：

| 并发 Agent 数 | 采样模式 | 前缀命中率 | TTFT p50 | 聚合 Decode (`tok/s`) | 单 Agent 中位速度 (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agent（甜点推荐）** | 贪心 / 关闭思考 | `99.76%` | **`0.31 s`** | **`285.5`** | **`71.5`** |
| **6 Agent** | 贪心 / 关闭思考 | `99.76%` | **`0.42 s`** | **`289.9`** | **`48.4`** |
| **8 Agent** | 贪心 / 关闭思考 | `99.76%` | **`0.51 s`** | **`329.0`** | **`41.1`** |
| **8 Agent（生产随机）** | `temp=0.6` / 开启思考 | `99.77%` | **`0.53 s`** | **`218.9`** | **`27.6`** |

### 3. 全长度冷 Prefill（`24K → 256K`）与 `2 × 146K` 双并发重上下文解码

**（a）单流全长度冷 Prefill + 长上下文解码（100% 无损 BF16 稀疏索引，`cached=0`）**

| 上下文长度 | 实测 Prompt | 冷 Prefill (`tok/s`) | 冷 TTFT | 关闭思考 Decode | 开启思考 Decode | 捞针校验（关/开思考） |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`24K`** | `23,524 tok` | **`7,924.1 tok/s`**（开思考 **`8,883.8`**） | **`2.97 s`**（开思考 **`2.65 s`**） | **`86.1 tok/s`** | **`103.3 tok/s`** | 2/2 精确命中 |
| **`34K`** | `34,038 tok` | **`8,829.5 tok/s`** | **`3.86 s`** | **`76.0 tok/s`** | **`79.4 tok/s`** | 2/2 精确命中 |
| **`136K`** | `138,866 tok` | **`8,454.5 tok/s`** | **`16.43 s`** | **`80.6 tok/s`** | **`80.2 tok/s`** | 2/2 精确命中 |
| **`205K`** | `208,798 tok` | **`8,265.6 tok/s`** | **`25.26 s`** | **`85.1 tok/s`** | **`80.9 tok/s`** | 2/2 精确命中 |
| **`256K`** | `260,190 tok` | **`8,082.5 tok/s`** | **`32.19 s`** | **`88.6 tok/s`** | **`75.8 tok/s`** | 2/2 精确命中 |

*注：上表为含 HTTP / 分词 / IPC 的端到端在线实测（开启思考下 `24K` `8,883.8 tok/s / 2.65 s`、`34K` `8,714.5 / 3.90 s`、`136K` `8,370.3 / 16.59 s`、`205K` `8,136.0 / 25.66 s`、`256K` `7,980.6 / 32.60 s`，10/10 捞针全命中）。纯引擎真实 `260,280`-token 冷启动（`env -i` 零环境变量）达 **`8,015.1 tok/s`（`32.47 s`）**；纯引擎 `--profile`（20K 默认分块）达 **`9,539 tok/s @ 24K`**、**`9,145 tok/s @ 128K`**、**`8,713 tok/s @ 256K`**（4K 分块达 `8,950 / 8,566 / 8,116 tok/s`）。*

**（b）`2 × 146K`（超 128K）100% 同步重叠双并发 Decode**

两路各自装入完全独立的 ~146K 仓库上下文（冷 Prefill **`8,478.2 / 8,465.9 tok/s`**，**`17.23 s / 17.32 s`**，较 `v0.5.0` 再提速 **`+23.8%`**），再 100% 同步并发生成 512 tok：

| 场景 | Slot 0（`~146K` tok） | Slot 1（`~146K` tok） | 双路聚合 Decode | 表现说明 |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K 纯 Code**（关闭思考） | **`79.7 tok/s`** | **`101.8 tok/s`** | **`181.5 tok/s`**（均 `~90.8`/路） | 146K 重上下文下仍保持高吞吐并发 |
| **2 × 146K 长文/架构分析**（关闭思考） | **`35.5 tok/s`** | **`49.8 tok/s`** | **`85.3 tok/s`**（均 `~42.7`/路） | 分支复用 `124.9K` Anchor 缓存（85.5% 命中），QSA Top-512 稀疏 + GDN $O(1)$ 状态 |

### 4. 硬件 Roofline 理论天花板与达标率（Decode + Prefill 全算子深度解剖 · 零精度损失）

> **达标率定义**：`硬件 Roofline 达标率 = 硬件物理理论下限耗时 / 引擎实测耗时 × 100%`（越接近 `100%` 表示越逼近芯片物理极限）。所有测算均基于本机 **NVIDIA DRIVE Thor-U（`p3960-0010`，`14 SMs @ 1.530 GHz`，`24 MiB L2`，`256-bit LPDDR5X-8533`）** 真实物理上限：
> - **内存带宽上限**：理论针脚 **`273.1 GB/s`**，实测连续只读峰值 **`266.0 GB/s`**（`265.7–268.4 GB/s`），`591` 个空 CUDA Graph 节点调度底噪 **`0.35 ms`**。
> - **Blackwell `sm_110a` 第 5 代 Tensor Core 稠密算力上限**（`14 SMs × 1.530 GHz`）：**BF16 `175.5 TFLOPS`**（算存比脊点 `660 FLOPs/Byte`）· **FP8 `351.0 TFLOPS`**（脊点 `1,319 FLOPs/Byte`）· **NVFP4 `701.9 TFLOPS`**（脊点 **`2,639 FLOPs/Byte`**；2:4 稀疏标称 `1,403.8 TFLOPS`）。

#### （a）纯解码 Decode 硬件带宽 Roofline 与达标率（`--no-dflash`，26L LoRA，`pos=2K`）

通过 **原生 256-bit `ld/st.global.v8.u32`、0-ULP GDN `M=4` 状态延迟写回、HC4 单波次融合（`48/66 regs`）、MoE S1 Tensor Core MMA + 336-CTA 动态队列、PLE 5→2 融合与 28-CTA 并行 argmax**，纯解码在**零精度损失**前提下已全面顶死 LPDDR5X 硬件物理带宽墙：

| 负载场景（CUDA Graph / Eager） | 每步必读流量（含 `gdn_M=4`） | 物理传输底线（`266 GB/s` / 含 Graph 底噪） | 实测耗时与速度 | 有效等效带宽 | **硬件 Roofline 达标率**（相对实测极限 / 纯针脚 `273.1 GB/s`） | 状态结论 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **LM Head 单独（FP8 `248K×2K`）** | `0.509 GB` | `1.91 ms`（针脚 `1.86 ms`） | **`1.94 ms`** | **`262.4 GB/s`** | **`98.5%`**（针脚 `95.9%`） | **已顶死物理墙** |
| **单流 `B=1`（CUDA Graph）** | `~3.01 GB` | `11.32 ms`（`+0.35ms` Graph = **`11.67 ms`**） | **`12.88 ms`**（`77.6 tok/s`，Phase 0 `12.68 ms`） | **`233.7 GB/s`**（Ph0 `237.4`） | **`90.6%`**（Ph0 **`92.0%`** · 针脚 `85.6% / 86.9%`） | **逼近物理极限** |
| **投机验证 `VERIFY_T8`（`1×8`）** | `~5.46 GB` | `20.53 ms`（针脚 `19.99 ms`） | **`21.94 ms`**（`365 tok/s`） | **`248.9 GB/s`** | **`93.6%`**（针脚 `91.1%`） | **已顶死物理墙** |
| **4 路并发 `B=4`（CUDA Graph）** | `~4.70 GB`（~28 活跃专家） | `17.67 ms`（`+0.35ms` Graph = **`18.02 ms`**） | **`18.08 ms`**（`221.2 agg`，单路 `55.3`） | **`260.0 GB/s`** | **`97.7%`**（含 Graph **`99.7%`** · 针脚 `95.2%`） | **已顶死物理墙** |
| **8 路并发 `B=8`（CUDA Graph）** | `~6.25 GB`（~44 活跃专家，含 L2 复用） | `~22.0–22.8 ms`（含 Graph 底噪） | **`23.29 ms`**（`343.5 agg`，单路 `42.9`） | **`~260+ GB/s`** | **`~95%–98%`** | **已顶死物理墙**；更高体验由 DFlash2 摊薄实现 |

#### （b）Prefill 全算子硬件 Roofline 与达标率（`--profile`，`8×262K`，26L LoRA，Prefill Wave-6）

由于 Thor-U 的 NVFP4 算存比脊点高达 **`2,639 FLOPs/Byte`**，40 层 256 个 NVFP4 专家读一遍权重就需 **`18.29 GB / 266 GB/s = 68.7 ms`**。Wave-6 将默认分块推至 **`20,480` token**（把专家权重摊薄 `5×`），并配合 18 MiB L2 持久化锁定、L2 热 per-token FP8 GDN 输出、MoE-HC4 融合、10-CTA/SM 硬件 `ATOMS.ADD` 压缩与局部 `W=128` 互补排序，把整机 24K / 128K / 256K Prefill 全面推至 **`8,713–9,539 tok/s`**：

| Prefill 模块 / 整机阶段 | 瓶颈属性 | 实测耗时（`--profile`） | 严格物理理论底线（`266 GB/s` / 稠密 TC） | **硬件 Roofline 达标率** | 现状与优化进展 |
| --- | --- | ---: | ---: | ---: | --- |
| **LM Head**（末 token FP8） | 内存带宽 | **`1.98 ms`** | `1.91 ms` | **`96.5%`** | **已顶死物理墙** |
| **PLE**（Layer-1 扩张卷积 + 门控） | 内存带宽 | **`3.52 ms`**（20K `17.72 ms`） | `~2.15 ms`（4K） | **`61.1%`** | 消除 `scratch_gated` 往返 + 2D 并行 `v8` + Chunk-0 32 线程并发 NVMe 预取 |
| **MoE40（`T=4096`，Mode 9）** | 内存带宽（权重 + 激活） | **`136.20–136.69 ms`** | `99.7 ms`（零溢出理想）/ `~114 ms`（分块 GEMM） | **`73.1%`**（工程 **`~83.6%`**） | 较 `v0.5.0` 再省 **`-10.8 ms`**（`th=96` + `K_lg=16` 单流 + `ca` L2 gather + 融合进 HC4） |
| **MoE40（`T=20480`，Mode 9）** | 计算 + 激活访存 | **`468.71–468.81 ms`**（`22.9 ms/1K`） | `~322 ms`（`68.7 ms` 权重 5× 摊薄 + 激活） | **`68.7%`** | 每 token 耗时较 4K 再降 **`-31.3%`**，`18.29 GB` 权重读开销彻底摊薄 |
| **HC4 ×80（`T=4096 / 20480`）** | 内存带宽 + 融合 MoE/Pre-Amax | **`127.15 ms`** / **`605.91 ms`**（`121.2 ms/4K`） | `95.4 ms/4K`（双趟模型） | **`75.0%–78.7%`** | 18 MiB L2 持久化锁定 + `NT=2`（64 reg 0 spill）+ 融合 `silu_quant_down` & `up_prefold` |
| **GDN30（`T=4096 / 20480`）** | L2/访存 + 串行跨块递归 | **`124.48 ms`** / **`605.60 ms`**（`121.1 ms/4K`） | `46.2 ms/4K`（FP8 投影 + WY 流） | **`37.1%–38.2%`** | `macro_chunks=7`（16.6 MiB 100% 驻 L2）+ 单轮 FP32 `solve_wu=2` + L2 热 FP8 `out_v` + `prep_v7` |
| **QSA10（`T=4096`，`24K → 256K`）** | Union KV 读 + 100% 精确 BF16 索引 | **`63.38 → 110.55 ms`** | `22.1 → 36.3 ms` | **`32.8%–34.9%`** | 合并 `K/V/IQK` 单次 BF16 GEMM + 960t `filter_v4` + 10-CTA `compact_run_v4` + `W=128` 局部 zip |
| **QSA10（`T=20480`，`24K → 128K → 256K`）** | Union KV 读 + 100% 精确 BF16 索引 | **`443.90 → 537.04 → 648.01 ms`** | `110.5 → 181.5 ms`（理想 Top-2048） | **`~80%+`**（Union 修正） | 16K grp/shot + `cg` 流式 KV 加载 + 8W Flash，256K 端到端零损破 `8K` |
| **整机 `PREFILL_4K_24K`（`T=4096`）** | 综合 | **`457.67 ms`（`8,950 tok/s`）** | `228.9 ms` · 双趟 `269.3 ms` | **`50.0%`**（双趟 **`58.8%`**） | 较 `v0.5.0` **`-18.9 ms`**、较 `v0.3.0` **`+20.0%`** |
| **整机 `PREFILL_4K_128K`（`T=4096`）** | 综合 | **`478.16 ms`（`8,566 tok/s`）** | `235.3 ms` · 双趟 `275.7 ms` | **`49.2%`**（双趟 **`57.7%`**） | 较 `v0.5.0` **`-14.1 ms`**、较 `v0.3.0` **`+21.0%`** |
| **整机 `PREFILL_4K_256K`（`T=4096`）** | 综合 | **`504.65 ms`（`8,116 tok/s`）** | `243.1 ms` · 双趟 `283.5 ms` | **`48.2%`**（双趟 **`56.2%`**） | 较 `v0.5.0` **`-7.3 ms`**、较 `v0.3.0` **`+24.0%`** |
| **整机 `PREFILL_20K_24K`（`T=20480`）** | 综合（Wave-6 默认分块） | **`2,146.88 ms`（`9,539 tok/s`）** | — | — | **24K 纯引擎破 `9.5K tok/s`**（较 `v0.5.0` `8,595` **`+11.0%`**） |
| **整机 `PREFILL_20K_128K`（`T=20480`）** | 综合（Wave-6 默认分块） | **`2,239.57 ms`（`9,145 tok/s`）** | — | — | **128K 纯引擎破 `9.1K tok/s`**（较 `v0.5.0` `8,321` **`+9.9%`**） |
| **整机 `PREFILL_20K_256K`（`T=20480`）** | 综合（Wave-6 默认分块） | **`2,350.47 ms`（`8,713 tok/s`）** | — | — | **256K 满上下文破 `8.7K tok/s`**（真实 `260K` 全程冷启动 **`8,015.1 tok/s`**） |

#### （c）本轮 Prefill Wave-6 核心优化总览（严格遵守：在 NVFP4 基础上一点精度都不能降）

1. **`20,480`-token 大分块 + 显存工作区零拷贝池化（节省 `~6.8 GiB` 显存，256K HTTP 冷启动 `+27.0%`）**：默认 Chunk 1..N 升至 `20,480` token，将 40 层 `18.29 GB` NVFP4 专家权重读取次数压降 `5×`；同时将互斥的 HC4/GDN/QSA 阶段临时缓冲合入单一 `520 MiB` `ws_stage_pool_`、PLE 复用 `960 MiB` `ws_shared_big_`、DFlash2 `ws_aux_concat_` 仅保留末尾 `2048` 行（`400 → 40 MiB`）、启动期 `cuBLASLt` 调优零额外分配直接复用 `ws_shared_big_`，满配 `8×262K` + 27L 视觉依然平稳运行（空余 `0.59 GiB` GPU），`4×262K` 空余高达 `11.11 GiB`。
2. **GDN30 全链路 L2 驻留与单轮 FP32 融合（`4K -8.3 ms`，`20K 121.1 ms/4K`）**：`macro_chunks=7` 将工作集精准压进 `16.6 MiB < 24 MiB L2`；`k_gdn_conv_prep_fused_v7`（256t 寄存器预折叠 + 5 CTAs/SM）、单轮 FP32 `solve_wu=2`（`sm_Tkbf16` 双打包）、单 CTA 共享 `sm_T` 的 `WU_V2`、融合 `alpha/beta` 与 L2 热 per-token FP8 `out_v` 量化（直接喂入 `294 TF` `out_proj` 并把 `tok_scale` 延迟融进 HC4）。
3. **HC4 ×80 持久化 L2 锁定 + 融合 MoE/SiLU/Pre-Amax + `NT=2`（0 spill，0-ULP 精确）**：利用 Thor 18 MiB L2 持久化窗口锁定 `scratch_xn`；默认开启 `PICO_MOE_PREFILL_FUSE_HC4` 把 MoE gather-combine 直接融进 HC4 注入、`silu_quant_down` 融进 `up_mix_v4`、`w_up_row_scale*0.5` 预折叠进 TMEM drain，并在非 MoE 路径启用 64 寄存器 0-spill `NT=2` 双 token 合并核。
4. **QSA10 10-CTA/SM 硬件原子压缩 + 局部 `W=128` 互补排序 + 合并 `K/V/IQK`**：将 `K/V/IQK` 合并为单次 `[1664, 2048]` BF16 GEMM（省 2 次 `x_in` 读且零额外量化）；960t `filter_v4`（`TILE_T=3136`）+ 10-CTA/SM 硬件 `ATOMS.ADD` + 2K 寄存器缓存 `compact_run_v4`（`16384 grp/shot`）+ `W=128` 局部互补块排序与 `cg` 流式 8W Flash。
5. **MoE40 Mode 9 20K 调优 + PLE 32 线程 Chunk-0 并行预取**：Mode 9 默认 `th=96`、`K_lg=16` 单流 L2 热分组 GEMM 与 `ca` 缓存 gather；Chunk-0 同步 PLE 升级 32 线程并发 `O_DIRECT` 读取；修复 `8×262K` 单 Anchor 场景下 `is_stride` 越过 DFlash2 `2048` 窗口覆盖可用 Anchor 的边界问题（`2×146K` 分支缓存命中率 `0% → 85.5%`）。

### 5. 原生 Qwen4-VL 多模态视觉实测（100% 无损 BF16 27L ViT）

引擎默认直接加载原始 Safetensors 中的 **27 层 BF16 Vision Transformer + 2×2 Spatial Merger**（仅占 **`851.8 MiB`** 显存，可通过 `--no-vision` 关闭），支持 3D 交错 M-RoPE、OpenAI `image_url`（base64/data URI）与 Anthropic `image` block 原生接口；视觉注意力采用 **Q-tiled cuBLAS BF16 Tensor Core**（大图较标量注意力提速 **`6.6×–7.1×`**）：

| 测试图片（线上 `8×262K` + DFlash2 + LoRA，关闭思考 `t=0`） | 视觉 + 文本总 Token | 端到端首字 TTFT（含 ViT 编码） | 后续流式 Decode | 识别验收 |
| --- | ---: | ---: | ---: | --- |
| **`assets/banner.png`**（高分横幅） | `1,883 tok` | **`3.04 s`** | **`105.2 tok/s`** | 精准识别文字与指标 |
| **`assets/benchmarks.png`**（高分多图仪表盘） | `3,721 tok` | **`12.96 s`** | **`144.8 tok/s`** | 精准读取全部图表数据 |

### 6. 开源标准质量评测与零妥协精度验收

| 评测 / 校验项目 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval 全套 164 题实跑单测**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`154 / 164 = 93.90% Pass@1`**，单流均速 **`216.4 tok/s`** |
| **GSM8K 100 题数学推理**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`97 / 100 = 97.0% Exact Match`**，单流均速 **`170.2 tok/s`** |
| **QSA 稀疏索引 Top-512 召回率**（无条件纯 BF16，零有损近似） | **`100.00%`（512/512）**；`tcgen05` Flash-Sparse-4 V4 全 FP32 TMEM 累加（`max_err = 0.00073`） |
| **`--test-kernels`**（63 项 `sm_110a` PTX / `tcgen05` / Mode 9 Grouped NVFP4 / 5 项视觉 ViT 单测） | **63/63 全过**（`env -i` + `CUDA_LAUNCH_BLOCKING=1`：`moe_tcgen05_nvfp4 rel_l2=0, max_err=0`、`qsa_indexer_tiled` 100% 位级精确） |
| **`--test-parity`**（贪心 DFlash2 开 vs 关）与 **`--test-batch4`**（`blk=8`） | **100% 位级一致**（单流与 4/4 并发槽位逐位一致；GDN `M=4` 与 `M=1` 0-ULP 逐位一致） |
| **`--test-prefix-cache`**（7 项 20K 分块 + 跨槽 D2D 克隆与三级驱逐保护） | **7/7 全过**（DFlash2 开/关双测，含 `22,528`/`26,624` 断点续传与 `20,479`/`1,535` 奇数边界审计），`max_logit_diff = 0.000000`，`cos = 1.00000000` |
| **20.9K 多轮前缀缓存 TTFT** | 直连 **`2.441 s → 0.097 s`（`25.3×`）**（冷 Prefill 自身提速至 `8,549 tok/s`） |
| **Claude Code 多小时真实编程负载**（`112K–173K` 长上下文，300+ 轮） | 缓存命中率 **`96.8%–99.2%`** · `pf_p50 = 356–574 ms` · `/health 8 ms` · `0` nvmap/OOM 报错 |

---

## Thor HugePages 内存页配置挡位（DRIVE OS 必看）

在 NVIDIA DRIVE OS RT 内核（`58.68 GiB` 可用统一内存，`2 MiB` 标准 HugePage）上，`nvmap_page_pool` 分配显存后不会主动归还主机内存。**运行前必须通过 `vm.nr_hugepages` 划定 GPU 显存上限**：

| 挡位场景 | 并发 × 上下文 | 推荐 `vm.nr_hugepages` | GPU 分区大小（`2 MiB/页`） | 引擎 GPU 占用（权重+FP8 DFlash2+KV+20K池化工作区） | GPU 余量 | 推荐 `PICO_PLE_CACHE_MB` | 主机 `MemAvailable` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **轻量单路** | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~27.48 GiB`（含视觉，`2 Tip + 4 Anchor`） | `~4.5 GiB` | `2048`（默认） | `~22 GiB` |
| **默认推荐（甜点首选）** | **`4 × 262,144`**（`1.05M` 总位置） | **`21760`** | **`42.50 GiB`** | **`~36.89 GiB`**（含视觉，`2 Tip + 4 Anchor`） | **`~5.6 GiB`**（48G 档 `11.11 GiB`） | `2048`（默认） | **`~11.5 GiB`** |
| **满载高并发（2M+ 上下文）** | **`8 × 262,144`**（`2.10M` 总位置） | **`24576`** | **`48.00 GiB`** | **`~47.41 GiB`**（含 852 MiB 视觉，`1 Tip + 1 Anchor`） | **`0.59 GiB`**（关视觉 `~1.44 GiB`） | **`1024`**（强烈建议） | **`~3.0 GiB`** |

```bash
# 一键应用 HugePages（默认 4×262K 填 21760；8×262K 填 24576）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## 手动部署指南（NVIDIA DRIVE Thor · 支持原厂 CUDA 12.x 车机开箱直跑）

> 完整自动化部署清单也可直接查看 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md)。

### 1. 一键安装自包含 CUDA 13 + `cuBLAS 13.11` 运行时与预编译单二进制

- **硬件**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，64 GiB 统一内存，原厂 DRIVE OS 内核即可，**无需升级系统 CUDA 驱动**）
- **零编译、零 Python 开箱直跑**：Release `v0.6.0` 提供自包含用户态运行包 `pico-thor-cuda13-runtime-v0.6.0.tar.gz`（含 CUDA 13.2 `compat` + `cuBLAS 13.11.0.59` + `libcudart.so.13` + 预编译 `v0.6.0` Wave-6 纯 C++ 单二进制 `pico-qwen4`），纯新车机**无需 `nvcc`、`g++` 或任何 Python 依赖**。

```bash
git clone https://github.com/tu95/pico-thor-qwen4.git
cd pico-thor-qwen4

# 拉取 Release v0.6.0 离线 CUDA 13 + cuBLAS 13.11 运行时与预编译单二进制（自动校验 SHA256）
./scripts/setup_cuda13_thor.sh
# 可选：若机器上有 g++ 且需要从源码重新编译，加 --with-toolkit（额外拉取 72 MiB 离线 nvcc 13.2）再执行 make -j$(nproc)
# ./scripts/setup_cuda13_thor.sh --with-toolkit && make -j$(nproc)
```

*（如处离线/内网车机环境，可先下载 Release `v0.6.0` 的压缩包和 `SHA256SUMS.txt` 后执行 `./scripts/setup_cuda13_thor.sh --offline-dir /path/to/assets`；国内拉取加速可设 `PICO_GH_MIRROR="https://gh-proxy.com/"`。）*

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
# 63 项内核自测（含 Mode 9 Grouped NVFP4 与 5 项视觉 ViT 单测）+ DFlash2 100% 贪心逐位一致验证
./build/pico-qwen4 --test-kernels
./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128

# 配置 HugePages（并自动屏蔽嵌入式系统分区配额清理守护进程）后一键安装 systemd 常驻服务（默认 4×262K 甜点档位）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*（切换 `8×262K` 时使用 `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`；如需额外库路径可追加 `PICO_EXTRA_PATH`、`PICO_EXTRA_LD_LIBRARY_PATH`，如需鉴权可设 `PICO_API_KEY`。）*

### 4. Web 监控测速面板与 API 调用（OpenAI & Claude Code 原生兼容）

服务启动后即可直接访问内置 Web 面板与完整 API：
- **实时纯 GPU 监控 & 一键测速台（中/英切换）**：`http://<thor-ip>:8000/`（含 `Decode` `×1`～`×16` 并发压测与 `Prefill` `4K`～`256K` 冷启动压测）
- **实时对话/工具调用抓包面板**：`http://<thor-ip>:8000/api-monitor`

```bash
# 健康检查、SGLang 运维端点与 Prometheus 指标（默认同时输出 pico_qwen4_* 与 vllm:* 兼容指标）
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics

# OpenAI /v1/chat/completions（亦支持 /v1/completions、/v1/responses 与 /v1/responses/input_tokens）
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用 C++17 写一个 LRU 缓存。"}],"max_tokens":512,"stream":true}'

# 直连 Claude Code（Anthropic /v1/messages + /v1/messages/count_tokens）
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# 全协议接口与面板自动化回归测试（11 项全覆盖）
python3 tests/test_sglang_api.py http://127.0.0.1:8000

# 复现标准化测速
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
```

---

## 核心架构与工程设计

- **硬件与默认配置**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，14 SMs @ 1.53 GHz，24 MiB L2，228 KiB SMEM/SM，512 TMEM cols，实测 256-bit LPDDR5X 连续只读 **`265.7–268.4 GB/s`**），`--dense-dtype fp8 --kv-dtype fp8`，默认 **FP8 DFlash2 + 共享 FP8 `lm_head`** + **无损 BF16 27L ViT**（`--no-vision` 可关）。
- **cuBLAS 13.11 Grouped NVFP4 混合 MoE（Mode 9）+ 2D TMA `tcgen05` + 启动期自动选优（`src/kernels/moe_nvfp4.cu`, `dense.cu`）**：运行时探测 `cublasLtGetVersion() >= 130400`，自动启用 **Mode 9**（2D TMA 8 级 `164–177 KiB` SMEM 原生 `sm_110a` 分组 `tcgen05.mma.kind::mxf4nvf4.block_scale.block16` 处理小专家并与 shared expert 重叠 + L2 热块 gather + `cuBLAS 13.11` 分块 Grouped NVFP4 GEMM 零同步处理大专家，`th=160` + `combine_v8`），旧版 CUDA 13.2 下零修改回退 Mode 5；启动期一次性完成 FP8 与 BF16 `cublasLt` 启发式实测选优。
- **原生多模态视觉编码器（`src/kernels/vision.{cuh,cu}`, `src/http/vision_prep.{hpp,cpp}`）**：27 层 BF16 ViT + 2×2 Spatial Merger + 3D 交错 M-RoPE + Q-tiled cuBLAS BF16 Tensor Core 视觉注意力（大图提速 `6.6×–7.1×`），纯 C++ 内置解码 / EXIF 旋转 / Keys 双三次插值 / BF16 打包（零 Pillow / numpy），直连 OpenAI `image_url` 与 Anthropic `image` 接口。
- **Blackwell `tcgen05` UMMA + TMEM Flash-Sparse-4 V4（`src/kernels/qsa.cu`）**：全 FP32 TMEM 累加、零哈希零排序直接 Union 构建、无条件 100% 位级精确 BF16 262K 稀疏索引；Prefill 全套零 SMEM 256-bit `v8` 预处理 + 10-warp 三级流水 TMA `tcgen05` 精确 BF16 索引核（精确 512 种子 + 零重写 `min_key` Fast Path 3 + 10-CTA/SM 硬件 `ATOMS.ADD` 精确压缩），260K 解码采用 256-bit `v8` MMA 评分核与无分歧基数 Top-512 选择器。
- **14-SM 单波双缓冲 TMEM HC4 + 2D 并行 `v8` PLE & 融合解码（`src/kernels/hc4.cu`, `ple.cu`, `dense.cu`）**：`k_hc4_up_mix_tcgen05_v3` 将 512 列 TMEM 拆为 2×256 列乒乓缓冲实现 MMA 与尾处理 100% 重叠 + XOR 转置 256-bit `v8` 直写（0 spill）；PLE 消除 `128 MiB` `scratch_gated` 往返并以 2D 并行 256-bit `v8` 扩张卷积替换 4096 步串行循环；全链路 FP8 辅助核 256-bit `v8` 化；Decode/Verify（`T=1..64`）单 CTA 融合路由、`S1` Tensor Core MMA、`336-CTA` 动态专家队列、HC4 单波次调度（`48/66 regs`）、PLE 5→2 融合与 28-CTA 并行 argmax。
- **用户态 2-Way PLE 缓存 + 真异步 Layer-0 重叠预取（`src/safetensors.cpp`, `src/engine.cu`）**：Layer-1 巨型 PLE n-gram 表通过 `O_DIRECT` + 4 KiB 页合并回填实现 **0 显存占用**，与 GPU Layer-0 并行隐藏 NVMe I/O。
- **精确 FP32 GDN & 纯 C++20 单进程连续批处理服务（`src/kernels/gdn.cu`, `src/main.cu`, `src/http/*`, `web/*`）**：FP32 2-Row `v8.u32` GDN WY-8 + 0-ULP `M=4` 状态延迟写回 + L2 驻留 `macro_chunks=7` 持久 Chunk-64 Prefill；`B=1..8` 全槽位静态拆分 CUDA Graph、自适应 DFlash2 步长、GPU 精确 Radix Top-K 采样、跨槽 D2D 前缀克隆 + 三级驱逐保护；进程内直连纯 C++ HTTP/SSE 服务器（零 Unix Socket IPC、零 Python）、零依赖 Prometheus `/metrics`、纯 GPU 实时 Web 监控与内置多并发/冷预填充测速台。

---

## 仓库目录

```text
pico-thor-qwen4/
├── assets/
│   ├── banner.png                 # 项目主视觉头图
│   ├── benchmarks.png             # 实测速度全景图表（中文）
│   └── benchmarks-en.png          # 实测速度全景图表（English）
├── DEPLOY_AGENT.md                # Coding Agent 一句话自动部署操作手册
├── THIRD_PARTY_LICENSES           # 第三方开源组件 MIT / OFL 许可声明
├── Makefile                       # sm_110a 构建配置（自动探测 ./cuda13/ 与相对 RPATH）
├── src/
│   ├── common.cuh                 # Qwen4-35B-A3B & DFlash2 常量、sm_110a PTX 工具函数
│   ├── safetensors.{hpp,cpp}      # HF safetensors 直读索引 + O_DIRECT 2-way PLE 缓存
│   ├── weights.{cuh,cu}           # 异步权重加载 + 动态 FP8/NVFP4 缩放重排 + 正交 LoRA
│   ├── engine.{cuh,cu}            # 静态 CUDA Graph、跨槽前缀缓存、连续批处理、63 项自测
│   ├── main.cu                    # CLI、--bench、--profile、自测与 --serve-http 单进程入口
│   ├── http/
│   │   ├── tokenizer.{hpp,cpp}    # 原生 C++20 Qwen4 BPE 分词器（零 Python，23× 提速）
│   │   ├── qwen4_chat.{hpp,cpp}   # ChatML 模板、思维链与工具调用流式解析
│   │   ├── vision_prep.{hpp,cpp}  # 纯 C++ 图像解码、EXIF、smart_resize 与 BF16 打包
│   │   ├── metrics_store.{hpp,cpp}# Prometheus /metrics + Web UI SSE 状态/日志/抓包采集器
│   │   ├── pico_engine_runner.*   # 进程内零 IPC 连续批处理调度与实时 GPU/Slot 遥测
│   │   └── http_server.{hpp,cpp}  # OpenAI / Anthropic / SGLang 运维端点 + 静态 Web 服务
│   └── kernels/
│       ├── dense.{cuh,cu}         # 256-bit v8 FP8 GEMV、inline MMA、cuBLAS 13.11 Grouped NVFP4、FP8 启动自动选优、28-CTA argmax
│       ├── hc4.{cuh,cu}           # 4-stream Hyper-Connection 单波次融合核 + L2 持久化锁定 + 秩-2 正交投影
│       ├── ple.{cuh,cu}           # Layer-1 Per-Layer N-gram Embedding + 5→2 融合空洞卷积
│       ├── gdn.{cuh,cu}           # Gated DeltaNet：0-ULP M=4 延迟写回、FP32 WY-8、L2 驻留持久 Chunk-64 Prefill
│       ├── qsa.{cuh,cu}           # Blackwell tcgen05 Flash-Sparse-4 V4 + 100% 精确 BF16 262K 索引器
│       ├── moe_nvfp4.{cuh,cu}     # 256E top-8 NVFP4 MoE（Mode 9 混合 Grouped NVFP4 + S1 MMA + 336-CTA 动态队列）
│       ├── dflash2.{cuh,cu}       # 5 层 FP8 DFlash2 草稿器 + Split-14 注意力 + CandidateSelector
│       └── vision.{cuh,cu}        # 27 层 BF16 Qwen4-VL ViT + 2×2 Merger + Q-tiled cuBLAS Tensor Core 注意力 + 3D M-RoPE
├── third_party/                   # 单头文件 C++ 依赖（cpp-httplib、nlohmann/json、stb_image）
├── web/                           # 零构建纯 GPU 监控面板 + /api-monitor + 内置多并发/冷预填充测速台
├── serve-qwen4.sh                 # 单进程启动脚本（自动探测 ./cuda13/，零 Python）
├── ensure_hugepages.sh            # Thor HugePages 内存页、journald 上限与分区清理守卫
├── install_service.sh             # 幂等 systemd 生产服务安装脚本
├── scripts/
│   ├── setup_cuda13_thor.sh       # 离线 CUDA 13 + cuBLAS 13.11 运行时一键安装脚本
│   └── thor_bench.py              # 标准化端到端 HTTP 流式测速脚本
└── tests/
    ├── test_cpp_tokenizer.cpp     # C++20 分词器单测
    └── test_sglang_api.py         # 11 项全协议 API / 视觉 / /metrics / Web 面板回归测试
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
- 内置 Web 监控与测速面板分别基于 MIT 开源项目 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash) 改造与启发，C++ 服务端使用 [`cpp-httplib`](https://github.com/yhirose/cpp-httplib)、[`nlohmann/json`](https://github.com/nlohmann/json) 与 [`stb_image`](https://github.com/nothings/stb)，完整许可声明见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)。

---

## 开源协议

[MIT](LICENSE)
