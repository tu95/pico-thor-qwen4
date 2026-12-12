![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> ·
  <a href="README.en.md">English</a> ·
  <a href="DEPLOY_AGENT.md">Agent 自动部署文档</a> ·
  <a href="https://github.com/tu95/pico-thor-qwen4/releases">Releases</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++20 / PTX 单二进制推理引擎与 HTTP 服务，**零 PyTorch、零 Python 运行时依赖**，直接加载原始 Hugging Face Safetensors 运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2 + Pairwise-DDTree` + 原生 BF16 27L 视觉编码器**。

全程严守 **在 NVFP4 基础上零精度损失**（无损 BF16 稀疏索引 + FP32 累加 + 100% 贪心逐位一致），内置 OpenAI / Anthropic / SGLang 兼容 API、纯 GPU 监控面板与一键测速台。

| 冷 Prefill（`24K → 256K`） | 单流 / 6 路并发解码 | 单 Thor 多 Agent 混合并发（`v0.8.0`） | 纯 C++20 单二进制 |
| :---: | :---: | :---: | :---: |
| **`8,966 → 8,133 tok/s`**<br>256K 仅 `32.16s` · 10/10 捞针全中 | **`176.2 tok/s`** 单流代码<br>**`296.3 tok/s`** 6 路 Agent 聚合 | 4×工具+2×解码 **`2.42×`** · TTFT **`2.97×`**<br>6 路解码 max ITL **`-69.4%`** · 10 会话 **`11.8×`** | **零 Python · 零 IPC**<br>防死循环护栏 + Web 监控测速台 |

---

## 内置纯 GPU Web 控制台 & 一键测速台

启动服务后浏览器直接访问 `http://<thor-ip>:8000/`（与 API 共用 8000 端口，零额外进程，中/英切换，全尺寸响应式布局）：

![pico-thor-qwen4 Web Dashboard](assets/ui-dashboard.png)

<table>
  <tr>
    <td width="50%">
      <img src="assets/ui-benchmark.png" alt="Built-in Benchmark Tab" />
      <p align="center"><b>一键测速台（快捷键 <code>B</code>）</b>：浏览器内直测 Decode 并发（<code>×1</code>～<code>×16</code>）与 Prefill 冷启动（<code>4K</code>～<code>256K</code>）</p>
    </td>
    <td width="50%">
      <img src="assets/ui-monitor.png" alt="Request Monitor (/api-monitor)" />
      <p align="center"><b>请求抓包视图（<code>/api-monitor</code>）</b>：实时查看每条请求的输入、思考链、工具调用、回复与耗时明细</p>
    </td>
  </tr>
</table>

- **实时监控面板（`/`）**：大字实时 Decode / Prefill 速度与 60s 曲线、统一内存构成（权重 / KV / 工作区 / 空闲）、全槽位上下文与前缀缓存命中率、实时日志。
- **一键测速台（`B`）**：16 组独立代码任务防缓存作弊，直出聚合吞吐、单流均值、TTFT 与 DFlash2 接受长度（AL），一键复制结果。
- **零依赖接口**：单进程内置 OpenAI（Chat / Completions / Responses）、Anthropic（Messages / `count_tokens`）、SGLang 运维端点与 Prometheus `/metrics`。

---

## 快速上手

### 一句话交给 Coding Agent 自动部署

在任意 NVIDIA DRIVE Thor（含原厂 CUDA 12.x 车机）上，直接复制给 **Claude Code / Codex / OpenClaw / Cursor**，Agent 会按 [`DEPLOY_AGENT.md`](DEPLOY_AGENT.md) 自动完成免刷机 CUDA 13 运行时安装、HugePages 配置、权重拉取、零损校验与 systemd 上线：

```text
请阅读并严格按照 https://raw.githubusercontent.com/tu95/pico-thor-qwen4/main/DEPLOY_AGENT.md 的步骤，在这台 NVIDIA DRIVE Thor 上自动部署并验收 pico-thor-qwen4：拉取离线 CUDA 13 + cuBLAS 13.11 运行时（免刷机、无需改系统驱动、零 Python 运行依赖），默认按 4×262K 甜点档位部署（如我指定 6×262K 或 8×262K 再按对应路数配置），上线后验证 http://<本机IP>:8000/ 与 /api-monitor，最后汇报 API 地址与实测速度。
```

### 手动 3 步部署

```bash
# 1. 拉取代码 + 离线 CUDA 13.2 compat / cuBLAS 13.11 运行时 + 预编译 v0.8.0 二进制（零编译开箱即用）
git clone https://github.com/tu95/pico-thor-qwen4.git && cd pico-thor-qwen4
./scripts/setup_cuda13_thor.sh
# （可选：如需本机从源码重编，追加 --with-toolkit 并执行 make -j$(nproc)）

# 2. 下载原始 HF Safetensors 权重（零格式转换）
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4  --local-dir models/Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2

# 3. 零损自测 + 配置 HugePages + 一键安装 systemd 服务（默认推荐 4×262K 甜点档）
./build/pico-qwen4 --test-kernels
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 ./install_service.sh
```

> **可选 L2 内存前缀缓存（默认关闭 `0`，零硬盘写入、零主机 RAM 占用）**：在 `6×262K` 等多 Agent 轮换场景下，可从空闲 GPU 分区直接划出 `--kv-ram-cache-gb 3.0`（或 `PICO_KV_RAM_CACHE_GB=3.0`），固定 16 MiB 显存块池、零碎片、完全不写闪存，10 会话 6 槽轮换第二轮命中率从 `0% → 96.4%`，TTFT 由 `2,859ms → 242.9ms`（**`11.8×`**）。

```bash
# 直连 OpenAI API 或 Claude Code
curl http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用 C++20 写一个 LRU 缓存"}],"max_tokens":512,"stream":true}'

export ANTHROPIC_BASE_URL="http://127.0.0.1:8000" ANTHROPIC_API_KEY="local-thor" ANTHROPIC_MODEL="qwen4-35b-a3b"
claude
```

---

## `v0.8.0` 实测性能（NVIDIA DRIVE Thor · `6 × 262K` · 100% 零损）

![pico-thor-qwen4 benchmark overview](assets/benchmarks.png)

### 1. `v0.8.0` 单 Thor 多 Agent 混合并发 & 防死循环升级（同机 `6×262K` 实测）

针对单台 Thor 跑多 Agent 工具调用、长短会话混跑与高频轮换，`v0.8.0` 在严守 NVFP4 零精度损失前提下，全栈落地 **统一 Varlen Prefill+Decode 同批打包**、**常驻 12 线程 PLE I/O 池与 DFlash2 零成本隐藏根 Token I/O**、**小批量 `MT=1` NVFP4 MoE (`T≤64`) 与校准 DDTree 迟滞阈值**、**主机 Pinned PLE 瘦身 `-720 MiB` + `2+2` ChatML 粘性检查点**、**成本衰减 6 槽驱逐** 以及 **生产级防死循环护栏**（默认关闭破坏 IP/Flag 的激进 DRY，保留 `</think>` 边界重置、低多样性环检测与 `reasoning_effort` 预算护栏）：

| 真实多 Agent 并发场景（Thor `6×262K` 实测） | `v0.7.0` 基线 | `v0.8.0` | 提升 |
| --- | ---: | ---: | ---: |
| **`W2` 混合并发（4×工具回灌 + 2×持续解码）总耗时** | `4.074 s` | **`1.684 s`** | **`2.42×`** |
| ├─ 4 路工具均值 TTFT / 同时解码速度 | `2,225.5 ms` / `36.6 tok/s` | **`750.0 ms`** / **`55.8 tok/s`** | **`2.97×`** / **`+52.5%`** |
| └─ 解码流 P99 ITL / Max ITL（防卡顿） | `727.3` / `787.4 ms` | **`197.8`** / **`403.7 ms`** | **`-72.8%`** / **`-48.7%`** |
| **`W1` 6 路满槽并发解码**（聚合 / Max ITL） | `192.3 tok/s` · `540.2 ms` | **`222.4 tok/s`** · **`165.2 ms`** | **`+15.7%`** · **`-69.4%`** |
| **`W3` 重载混合（4×解码 + 2×12K 冷 Prefill）** | P99 `533.5` / Max `638.2 ms` | **P99 `313.5` / Max `339.1 ms`** | **`-41.2%`** / **`-46.9%`** |
| **`W4` 4 路并发冷 Prefill Burst（4×1.6K）** | `4,795 tok/s` (`1.358 s`) | **`6,648–6,835 tok/s`**（单步 **`8,008`**） | **`+42.5%`** |
| **`W5` 6 Agent × 4 轮多轮对话** | — | **`10.595 s`** · 命中 **`89.2%`**（理论 `99.7%`） | TTFT `633.8 ms` |
| **`W6` 10 重会话轮换 6 槽**（`--kv-ram-cache-gb 3.0`，0 主机 RAM） | `17.449 s` · `0%` · TTFT `2,859 ms` | **`9.775 s` · `96.4%` · TTFT `242.9 ms`** | **`1.79×`** · **`11.8×` TTFT** |

### 2. 核心解码、高并发、`2 × 146K` 与多模态视觉实测

| 测试场景（`6×262K` + FP8 DFlash2 + DDTree + 26L LoRA + 27L BF16 ViT） | 关闭思考（`t=0`） | 开启思考（`t=0`） | 生产随机（`temp=1.0`） |
| --- | ---: | ---: | ---: |
| **单流 Code / 散文 / JSON** | **`175.9`** / **`88.2`** / **`207.5`** `tok/s` | **`176.2`** / **`98.6`** / **`167.2`** `tok/s` | **`165.8`** / **`93.7`** / **`210.1`** `tok/s` |
| **2 路 / 4 路 / 6 路纯 Code 聚合** | **`246.5`** / **`280.6`** / **`286.5`** `tok/s` | — / **`217.3`** / **`238.9`** `tok/s` | 4 路 `212.4` / JSON `311.1` `tok/s` |
| **4 / 6 路多轮 Pi Agent**（`26K` ctx + 6 工具，`99.76%` 缓存） | **`282.3`**（`69.9`/路）/ **`296.3`**（`49.1`/路） | TTFT `0.33s / 0.42s` | 工具调用 `100%` 命中 |
| **`2 × 146K` 同步双并发（Code / 长文）** | **`203.3 agg`**（`87.8 + 115.5`）/ **`106.1 agg`** | 冷装载 **`8,505 tok/s` (`17.2s`)** | 146K 下突破 200+ tok/s |
| **原生多模态视觉（`banner.png` / `benchmarks.png`）** | TTFT **`2.69s`** / **`12.66s`** | Decode **`200.9`** / **`153.5 tok/s`** | BF16 27L ViT (`852 MiB`) |

### 3. 全长度冷 Prefill（`24K → 256K`）与长上下文解码（10/10 捞针全中）

| 上下文 | 实测 Prompt | 冷 Prefill（关 / 开思考） | 冷 TTFT | 长上下文 Decode（关 / 开思考） | 捞针校验 |
| --- | ---: | ---: | ---: | ---: | :---: |
| **`24K`** | `23,524 tok` | **`8,966.1`** / **`8,899.8 tok/s`** | **`2.62 s`** | **`87.6`** / **`107.9 tok/s`** | 2/2 PASS |
| **`34K`** | `34,037 tok` | **`8,865.1`** / **`8,760.3 tok/s`** | **`3.84 s`** | **`94.1`** / **`102.5 tok/s`** | 2/2 PASS |
| **`136K`** | `138,865 tok` | **`8,488.1`** / **`8,408.6 tok/s`** | **`16.36 s`** | **`96.7`** / **`99.5 tok/s`** | 2/2 PASS |
| **`205K`** | `208,799 tok` | **`8,297.2`** / **`8,183.5 tok/s`** | **`25.17 s`** | **`104.0`** / **`92.6 tok/s`** | 2/2 PASS |
| **`256K`** | `260,191 tok` | **`8,089.4`** / **`8,003.2 tok/s`** | **`32.16 s`** | **`109.3`** / **`96.0 tok/s`** | 2/2 PASS |

*20.9K 多轮前缀缓存 TTFT：**`2.430s → 0.086s`（`28.2×`）**。*

### 4. 标准质量评测与零损验收

| 验收项目 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval (164 题)** & **GSM8K (100 题)** | **`93.90% Pass@1`** (`154/164`) · **`97.0% EM`** (`97/100`) |
| **内核与精度自测** (`--test-kernels` / `parity` / `batch4,8` / `mixed-agent`) | **77/77 内核全过** · 单流 / 4 路 / 8 路 / Varlen 打包 **100% 逐位一致**（`0.000000`） |
| **前缀缓存与 L2 内存缓存** (`--test-prefix-cache`) | **全过**（含 `2+2` ChatML 粘性保护 + L2-RAM `3.0 GiB` 往返 **`max_logit_diff = 0.000000`**） |
| **防死循环与真实日志回放** (`test_antiloop` + 3,440 轮实网渗透 Agent) | **38/38 ASan/UBSan 全过** · `7/7` 改写死循环精准拦截 · **`0/3,433` 误杀** |
| **全协议接口与面板回归** (`tests/test_sglang_api.py` + Chrome 验收) | **12/12 API 全过**（含 `/api/bench`）+ 4 尺寸 × 5 标签页 + `/api-monitor` 零报错 |

---

## 技术细节（点击展开）

<details>
<summary><b>⚙️ Thor HugePages 内存档位表（1× / 4× / 6× / 8× 262K）与可选 L2 内存前缀缓存</b></summary>

在 DRIVE OS RT 内核（`58.68 GiB` 可用统一内存，`2 MiB`/页）上，运行前需通过 `vm.nr_hugepages` 划定 GPU 显存分区：

| 挡位 | 并发 × 上下文 | `vm.nr_hugepages` | GPU 分区 | Checkpoints / 槽 | 引擎 GPU 占用（含视觉） | GPU 余量 | `PICO_PLE_CACHE_MB` |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 轻量单路 | `1 × 262K` | `16384` | `32.0 GiB` | `2 Tip + 4 Anchor` | `~27.5 GiB` | `~4.5 GiB` | `2048` |
| **推荐甜点（默认）** | **`4 × 262K`** | **`21760`** | **`42.5 GiB`** | `2 Tip + 4 Anchor` | `~36.9 GiB` | **`~5.6 GiB`** | `2048` |
| **多 Agent 推荐** | **`6 × 262K`** | **`24576`** | **`48.0 GiB`** | **`2 Tip + 2 Anchor`** | **`42.56 GiB`**（`+L2 3G`: `45.56`） | **`5.44 GiB`**（`+L2`: `2.44`） | `1024` |
| 满载极限 | `8 × 262K` | `24576` | `48.0 GiB` | `1 Tip + 1 Anchor` | `47.41 GiB` | `0.59 GiB` | `1024` |

- **可选 L2 内存前缀缓存**：传 `--kv-ram-cache-gb <N>`（或 `PICO_KV_RAM_CACHE_GB=<N>`，默认 `0` 关闭），从 GPU 空闲显存划出固定 `16 MiB` 块池缓存被淘汰会话的完整 KV + GDN/PLE 状态，**零磁盘写入、零碎片、位级精确（`0.000000`）**。例如 `6×262K` 留 `5.63 GiB` 空闲时可安全设 `PICO_KV_RAM_CACHE_GB=4`（再留 `1.6 GiB` 余量）。

</details>

<details>
<summary><b>📊 硬件 Roofline 理论天花板与核心内核架构</b></summary>

基于本机 **NVIDIA DRIVE Thor-U（`14 SMs @ 1.53 GHz`，`24 MiB L2`，`228 KiB SMEM/SM`，`512 TMEM cols`，实测 256-bit LPDDR5X 只读 `266.0 GB/s`，Blackwell `sm_110a` 稠密算力 BF16 `175.5` / FP8 `351.0` / NVFP4 `701.9 TFLOPS`）**：

| 模块 / 阶段 | 实测耗时 / 速度 | 硬件 Roofline 达标率 | 核心实现 |
| --- | ---: | ---: | --- |
| **LM Head（FP8 `248K×2K`）** | `1.94 ms` (`262.4 GB/s`) | **`98.5%`** | 256-bit `v8` 向量化 + 28-CTA 并行 argmax |
| **纯解码 `B=1` / `B=4` / `B=8`（CUDA Graph）** | `12.88` / `18.08` / `23.29 ms` | **`90.6%` / `97.7%` / `~96%`** | 0-ULP GDN `M=4` 延迟写回 + HC4 单波次融合 + MoE S1 MMA 336-CTA 动态队列 |
| **树式投机解码（`DFlash2 + Pairwise-DDTree`）** | 单流 `176.2` · 4 路 `280.6` · 6 路 `296.3 tok/s` | 带宽墙突破 | 15 µs GPU Best-First Pairwise 建树 + `wy8`-tree GDN/QSA 精确验证与提交 |
| **长上下文稀疏索引（`QSA10`，131K × `B=4`）** | 10L Score `1.78ms` + Top-512 `1.83ms` | Top-512 **`1.80×`** 提速 | 256-bit `v8` + SMEM Q 缓存 + 12-bit 两趟 SMEM 压缩精确 Top-512（PDL 重叠） |
| **Prefill Wave-6（`20K` 分块，`24K → 256K`）** | 纯引擎 `9,539 → 8,713 tok/s` | MoE `73%` / HC4 `79%` | Mode 9 混合 `cuBLAS 13.11` Grouped NVFP4 + 18 MiB L2 持久化锁定 + 20K 零拷贝池化 |
| **原生多模态视觉（27L BF16 ViT）** | `851.8 MiB` VRAM，Q-tiled TC `6.6–7.1×` | 100% 无损 BF16 | 纯 C++ 解码 / EXIF / Keys 双三次插值 / 3D 交错 M-RoPE |

</details>

<details>
<summary><b>📁 仓库目录结构</b></summary>

```text
pico-thor-qwen4/
├── assets/                    # banner、基准总览图与 Web 控制台高清截图
├── DEPLOY_AGENT.md            # Coding Agent 一句话自动部署操作手册
├── Makefile                   # sm_110a 构建配置（自动探测 ./cuda13/ 与相对 RPATH）
├── src/
│   ├── common.cuh             # 模型常量、sm_110a PTX 与 Blackwell PDL 辅助
│   ├── safetensors.{hpp,cpp}  # HF safetensors 直读 + O_DIRECT 2-way PLE 缓存
│   ├── weights.{cuh,cu}       # 异步权重加载、FP8/NVFP4 重排与正交 LoRA
│   ├── kv_l2_cache.{cuh,cu}   # 可选零写盘 L2 固定 16 MiB 块 GPU-RAM 前缀缓存
│   ├── engine.{cuh,cu}        # CUDA Graph、DDTree、跨槽前缀缓存、连续批处理与自测
│   ├── main.cu                # CLI、--profile、自测与 --serve-http 单进程入口
│   ├── http/                  # 原生 C++20 BPE 分词器、视觉预处理、HTTP/SSE 与 /metrics
│   └── kernels/               # dense / hc4 / ple / gdn / qsa / moe_nvfp4 / dflash2 / vision
├── web/                       # 零构建纯 GPU 监控面板、/api-monitor 与内置一键测速台
├── scripts/                   # setup_cuda13_thor.sh 与 thor_bench.py
└── tests/                     # test_cpp_tokenizer.cpp 与 11 项全协议 API 回归 test_sglang_api.py
```

</details>

---

## Roadmap

- [x] **DFlash2 + Pairwise-DDTree 紧凑树式验证**（Issue `#3`）：已在 `v0.7.0` 默认开启，全并发零损提速。
- [x] **评估 [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**：已完整实现并实测，Thor `266 GB/s` 带宽下 2 趟 BF16 草稿 + 2× LM Head 额外开销（`+4.9 ms/步`、`+2.3 GiB` 显存）使 `DFlash2 + Pairwise-DDTree` 端到端显著胜出，故生产默认保留后者。
- [ ] **调研 [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**：评估潜在空间循环推理适配器的质量与延迟权衡。

## 致谢与协议

- 特别致谢 [`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4) 的纯 CUDA 零框架设计理念；感谢 [`RadixArk`](https://huggingface.co/RadixArk) 与 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 开源权重。
- 内置 Web 控制台改造并启发自 MIT 开源项目 [`jesdga95/basalt`](https://github.com/jesdga95/basalt) 与 [`MiaAI-Lab/sparkDash`](https://github.com/MiaAI-Lab/sparkDash)，完整许可见 [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES)。
- License: [MIT](LICENSE)
