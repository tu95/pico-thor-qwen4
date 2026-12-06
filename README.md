![pico-thor-qwen4 banner](assets/banner.png)

<p align="center">
  <b>简体中文</b> · <a href="README.en.md">English</a> · <a href="https://github.com/tu95/pico-thor-qwen4/releases/tag/v0.2.1">Release v0.2.1</a>
</p>

# pico-thor-qwen4

面向 **NVIDIA DRIVE Thor**（Blackwell `sm_110a`）从零手写的纯 CUDA C++ / PTX 推理引擎与生产级 HTTP 服务，零 PyTorch / 零 `transformers`，直接加载原始 Hugging Face Safetensors 权重运行 **`Qwen4-35B-A3B-NVFP4` + `DFlash2`**。

### `v0.2.1` 核心亮点（100% 零妥协无损默认配置）

- **5K+ 级长上下文 Prefill（`100.00%` 位级无损 BF16 Indexer 无条件开启）**：引入 Blackwell `sm_110a` 第五代 **`tcgen05` UMMA + TMEM Flash-Sparse-4 V4**（全 FP32 TMEM 累加器，`max_err = 0.00073`）、零哈希零排序直接 Union 构建（提速 `9.6×`）、4 流 L2 常驻 `tcgen05` NVFP4 MoE 流水线，以及真正与 GPU Layer 0 重叠的 PLE NVMe 预取。**纯 BF16 零损模式下（Top-512 召回率 `100.00%`）**：
  - 真实 128K / 146K 非重复语料冷 Prefill 达 **`5,020.9–5,134.5 tok/s`**（相比 `v0.1` `2,618.8 tok/s` 提速 **`+91.7%`**）；
  - HTTP 端到端 24K / 96K / 140K 冷 Prefill 达 **`5,774.9 / 5,404.4 / 5,183.6 tok/s`**；
  - 满 260K 冷 Prefill 达 **`4,757.5 tok/s`**（`54.7 s` TTFT），且 **260K 单流解码达 `60.6 tok/s`（纯目标，`+25.2%`）/ `105.7 tok/s`（DFlash2）**；**`2 × 146K` 双并发同步解码纯代码达 `176.9 agg tok/s`（`79.2 + 97.7 tok/s`），相对短上下文几乎零衰减**！
- **零妥协精度与显存双赢**：彻底移除任何有损稀疏索引近似（无条件 100% 位级精确 BF16 索引）；默认开启 **FP8 DFlash2 + 共享 FP8 `lm_head`**（`PICO_DF2_NVFP4=0`），避免额外 NVFP4 草稿量化，**全并发场景更快且额外节省 `170 MiB` 显存**；实跑开源标准评测（关闭思考）**HumanEval 164 题 `93.90% Pass@1`（`210.7 tok/s`）**、**GSM8K 100 题 `98.0%`（`164.7 tok/s`）**。
- **逼近硬件带宽天花板 + `4/6/8` 路并发调优**：全热点核原生 256-bit `ld/st.global.v8.u32` 跑出 **`263.2 GB/s`** 实测带宽（无 DFlash2 4/8 路已压榨至 **`96–98%`** 物理极限）；`cuBLASLt` `tcgen05` FP8 下探至 `M>=48`（`VER6` 降 **`17.1%`**）、单 CTA 融合 MoE TopK+Scatter 扩至 `T<=64`、精细标定 `B=5..8` 自适应 `blk`：纯代码 4/6/8 路 **`254.8 / 252.8 / 278.0 agg tok/s`**、8 路结构化 JSON **`433.8 agg tok/s`**、8 路真实 Pi Coding Agent（16K 上下文 + 6 工具 + `99.4%` 前缀命中）**`271.5 agg tok/s`（TTFT `0.50 s`）**。
- **支持最高 `8 × 262,144` 静态全预分配并发槽位（`2.1M` 总上下文）**：内置槽内 GPU 前缀缓存 + 跨槽 D2D 前缀克隆 + 三级驱逐保护（`7/7` 场景 `max_logit_diff = 0.000000`），`8×262K` 满载后仍余 **`2.81 / 48.00 GiB` GPU 显存**，原生支持 `BREQ` 二进制 IPC、OpenAI `/v1/responses`、GPU 惩罚采样与 **Claude Code** 直连。

---

## NVIDIA DRIVE Thor 实测性能（`v0.2.1`）

### 测试平台与默认配置

| 项目 | 参数 |
| --- | --- |
| **硬件平台** | NVIDIA DRIVE Thor（Blackwell `sm_110a`，14 SMs @ 1.53 GHz，24 MiB L2，228 KiB SMEM/SM，512 TMEM cols） |
| **内存与 HugePages** | `58.68 GiB` 统一内存 / `42.50 GiB` GPU HugePages（`vm.nr_hugepages=21760`，0 swap；完整挡位见下方内存页表） |
| **实测 LPDDR5X 带宽** | 128-bit `uint4` `238.6 GB/s` / 原生 256-bit `ld/st.global.v8.u32` **`263.2 GB/s`** |
| **目标模型** | [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)（`--dense-dtype fp8 --kv-dtype fp8`） |
| **投机草稿器** | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)（默认原精度，接受长度零损，`--test-parity` 100% 逐位一致） |
| **可选消融 LoRA** | [`OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA)（精确 FP32 秩-2 正交子空间投影，仅占 `416 KiB` 显存，零额外耗时） |
| **默认槽位与显存占用** | **`4 × 262,144`** KV + GPU 前缀缓存池（`2 Tip + 4 Anchor`，权重 `20.51 GiB` + 槽位 `12.50 GiB` = `33.01 GiB`，余 **`7.66 GiB` GPU**；主机余 **`~13 GiB` 可用内存**） |

### 1. 标准化端到端 HTTP 测速（开启 DFlash2 + LoRA + `4×262K` + 100% 无损 BF16 Indexer）

基于 `scripts/thor_bench.py` 在 `v0.2` 完整 HTTP 服务上实测：

| 测试项 | Prompt / Output | 关闭思考（`enable_thinking=false`, `t=0`） | 默认思考（`enable_thinking=true`, `t=0`） | 生产随机采样（`temp=1.0, top_k=20, top_p=0.95`） | 捞针 / 校验 |
| --- | --- | ---: | ---: | ---: | --- |
| **`code_1x`**（单流 C++17 LRU） | 56 / 320 tok | **`164.3 tok/s`**（TTFT `0.092 s`） | **`120.1 tok/s`**（TTFT `0.188 s`） | — | PASS |
| **`prose_1x`**（单流技术散文） | 56 / 320 tok | **`81.3 tok/s`**（TTFT `0.091 s`） | **`74.8 tok/s`**（TTFT `0.107 s`） | — | PASS |
| **`struct_1x`**（单流 12 条 JSON） | 61 / 320 tok | **`206.6 tok/s`**（TTFT `0.095 s`） | **`137.6 tok/s`**（TTFT `0.119 s`） | — | PASS |
| **`code_4x`**（4 路并发 Python） | 4×49 / 1,024 tok | **`226.9 agg tok/s`**（`4.51 s`） | **`193.3 agg tok/s`**（`5.30 s`） | **`180.8 agg tok/s`**（`5.66 s`, 思考） | 4/4 PASS |
| **`struct_4x`**（4 路并发 JSON） | 4×61 / 1,024 tok | **`311.7 agg tok/s`**（`3.29 s`, 单路 `86–93`） | — | — | 4/4 PASS |
| **`prefill_24k`**（23.6K 冷 Prefill） | 23,583 / 25 tok | Prefill **`5,774.9 tok/s`**（TTFT `4.08 s`） | Prefill **`5,520.8 tok/s`** · Decode **`131.5 tok/s`** | — | `ALPHA-9042-THOR` 精准命中 |
| **`prefill_96k`**（94.1K 冷 Prefill） | 94,147 / 31 tok | Prefill **`5,404.4 tok/s`**（TTFT `17.42 s`） | Prefill **`5,318.4 tok/s`** · Decode **`106.1 tok/s`** | — | `OMEGA-7731-BLACKWELL` 精准命中 |
| **`prefill_140k`**（140K 冷 Prefill） | 140,066 / 12 tok | Prefill **`5,183.6 tok/s`** · Decode **`117.5 tok/s`**（TTFT `27.02 s`） | — | — | `EMERALD-5021-V02` 精准命中 |
| **`prefill_260k`**（260K 真实语料*） | 260,280 / 64 tok | Prefill **`4,752.4–4,757.5 tok/s`** · Decode **`105.7 tok/s`**（DFlash2, `AL=3.37`）/ **`60.6 tok/s`**（纯目标） | — | — | `COBALT-7391-ALPHA` 精准命中 |

*\*`prefill_260k` 为引擎直连真实 260K 语料冷 Prefill + 解码实测（同语料 HTTP 端到端冷 Prefill `4,698.0 tok/s`，TTFT `55.4 s`）。*

### 2. 多路并发 Code / Pi Coding Agent & `2 × 146K` 超长上下文实测（`v0.2.1`，`8×262K` 完全物理隔离）

在完全关闭外部访问的独立本机 `8×262K` 实例（FP8 DFlash2 + LoRA + `PICO_PLE_CACHE_MB=1024`，余 `2.81 / 48.00 GiB` GPU 显存）上实测：

**（a）纯 Code 多路并发（每路 512 tokens，`temp=0.0`）**

| 并发数 | 模式 | 聚合 Decode (`tok/s`) | 端到端聚合 Wall (`tok/s`) | 单路中位速度 (`tok/s`) | TTFT p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| **2 路** | 关闭思考 | **`164.3`** | `136.9` | **`82.2`** | `0.27 s` |
| **4 路** | 关闭思考 | **`254.8`** | `235.9` | **`64.1`** | `0.26 s` |
| **6 路** | 关闭思考 | **`252.8`** | `234.1` | **`40.8`** | `0.32 s` |
| **8 路** | 关闭思考 | **`278.0`** | `257.5` | **`35.0`** | `0.39 s` |
| **4 / 6 / 8 路** | 开启思考 | **`218.8 / 211.8 / 241.0`** | `205.2 / 202.6 / 229.2` | **`54.3 / 34.9 / 30.0`** | `0.25–0.39 s` |
| **8 路结构化 JSON** | 关闭思考 (`256 tok`) | **`433.8`** | `386.4` | **`54.6`** | `0.46 s` |

**（b）真实 Pi Coding Agent 并发（每路 ~16K 仓库上下文 + 6 个工具定义）**

Turn 1 冷启动工具调用全部命中（`4/4`、`6/6`、`8/8`）；Turn 2 热续写命中 **`99.1%–99.4%`** GPU 前缀缓存并流式输出 512 tok 完整 C++20 补丁与单测：

| 并发 Agent 数 | 采样模式 | 前缀命中率 | TTFT p50 | 聚合 Decode (`tok/s`) | 单 Agent 中位速度 (`tok/s`) |
| --- | --- | ---: | ---: | ---: | ---: |
| **4 Agent** | 贪心 / 关闭思考 | `99.1%` | **`0.43 s`** | **`224.0`** | **`55.9`** |
| **6 Agent** | 贪心 / 关闭思考 | `99.4%` | **`0.42 s`** | **`239.5`** | **`37.2`** |
| **8 Agent** | 贪心 / 关闭思考 | `99.4%` | **`0.50 s`** | **`271.5`** | **`32.5`** |
| **8 Agent（生产随机）** | `temp=0.6` / 开启思考 | `99.4%` | **`0.51 s`** | **`233.9`** | **`29.0`** |

**（c）`2 × 146K`（超 128K）100% 同步重叠双并发 Decode**

两路各自装入完全独立的 ~146K 仓库上下文（单路冷 Prefill **`5,134 tok/s`**，`28.5 s`），再 100% 同步发起 512 tok 并发解码：

| 场景 | Slot 0（`146.2K` tok） | Slot 1（`146.8K` tok） | 双路聚合 Decode | 对比短上下文 2 并发 |
| --- | ---: | ---: | ---: | --- |
| **2 × 146K 纯 Code**（关闭思考） | **`79.2 tok/s`**（TTFT `0.19 s`） | **`97.7 tok/s`**（TTFT `0.41 s`） | **`176.9 tok/s`**（均 `~88.5`/路） | **基本零衰减**（短上下文 `82.2`/路） |
| **2 × 146K 长文/架构分析**（关闭思考） | **`53.3 tok/s`** | **`48.1 tok/s`** | **`101.4 tok/s`**（均 `~50.7`/路） | QSA Top-512 稀疏 + GDN $O(1)$ 状态 |

### 3. 长上下文 Prefill & 260K 解码对比（100.00% 无损精度，零妥协）

| 场景 | `v0.1` 基线 | **`v0.2`（纯 BF16 稀疏索引，`100.00%` 512/512 召回）** | 提升 |
| --- | ---: | ---: | ---: |
| **128K 真实非重复语料冷 Prefill**（`131,072` tok） | `2,618.8 tok/s` (`50.05 s`) | **`5,020.9 tok/s`** (`26.11 s`) | **`+91.7%`** |
| **260K 真实语料冷 Prefill**（`260,280` tok） | `~2,500 tok/s` (`>100 s`) | **`4,757.5 tok/s`** (`54.71 s`) | **`~+90%`** |
| **260K 纯目标解码**（`B=1`, `--no-dflash`） | `48.4 tok/s` (`20.6 ms/tok`) | **`60.6 tok/s`** (`16.5 ms/tok`) | **`+25.2%`** |
| **260K DFlash2 投机解码**（`B=1`, `64 tok`） | — | **`105.7 tok/s`**（`AL=3.368`） | **260K 破百 tok/s** |

> **零妥协精度原则**：本引擎所有优化严格坚持 100% 最高无损精度，不引入有损稀疏索引或额外模型降量化；稀疏索引全程采用 **100.00% 位级无损 BF16（Top-512 召回率 512/512）**，`tcgen05` Flash-Sparse-4 V4 使用全 FP32 TMEM 累加器（`max_err = 0.00073`）。

### 4. 硬件内存带宽压榨上限分析（不开 DFlash2 投机解码，Roofline）

在完全不开启投机解码（`--no-dflash`）时，纯目标模型解码受限于 NVIDIA DRIVE Thor 实测 256-bit LPDDR5X 硬件带宽天花板（**`263.2 GB/s`**）。下表给出按精确读取字节数核算的理论物理上限与当前实测带宽利用率——**4 路与 8 路并发已逼近 96–98% 物理带宽极限，纯目标解码基本已压榨到头**：

| 并发 | 每步必读字节数（权重 + GDN 状态） | `263.2 GB/s` 物理理论上限 | 当前实测（`--profile`） | 硬件带宽利用率 | 说明 |
| --- | ---: | ---: | ---: | ---: | --- |
| **单流 `B=1`** | **`~3.05 GB`**（稠密/LM `2.35` + 8 活跃专家 `0.57` + GDN 状态 `0.13`） | `11.6 ms`（`86.3 tok/s`） | **`13.51 ms`（`74.0 tok/s`）** | **`85.8%`** | `LM Head` 达 `99.6%`、`GDN` 达 `98%`；剩余 `~1.9 ms` 在 `HC4×80` 与 `MoE T=1` |
| **4 路 `B=4`** | **`~5.02 GB`**（~30 活跃专家 `2.12` + 稠密/LM `2.40` + 4×GDN `0.50`） | `19.1 ms`（`210 agg`） | **`19.42 ms`（`206 agg`）** | **`98.2%`** | **已贴近硬件带宽极限** |
| **8 路 `B=8`** | **`~7.29 GB`**（~55 活跃专家 `3.89` + 稠密/LM `2.40` + 8×GDN `1.00`） | `~25.0 ms`（`~320 agg`） | **`25.93 ms`（`309 agg`）** | **`~96–98%`** | **已贴近硬件带宽极限**；更高吞吐需靠 DFlash2 摊薄权重读取 |

### 5. 静态 CUDA Graph 内核剖析（`--profile`，`v0.1` vs `v0.2.1`）

| 阶段 | `v0.1` | **`v0.2.1`（最新）** | 说明 |
| --- | ---: | ---: | --- |
| **`PREFILL_2048`**（`T=2048` 满 chunk） | `400.33 ms` (`5,116 tok/s`) | **`348.96 ms` (`5,869 tok/s`)** | **`+14.7%`**（`tcgen05` Flash V4 + 4-stream MoE + GDN/HC4） |
| **`DECODE_T1`**（`B=1` CUDA Graph，无 DFlash2） | `13.68 ms` (`73.1 tok/s`) | **`13.52 ms` (`74.0 tok/s`)** | Layer-0 重叠 PLE + `v8` 全栈 |
| **`VERIFY_T8 + DFlash2_draft7`**（`B=1`） | `21.09 + 3.46 = 24.55 ms` | **`21.82 + 3.43 = 25.25 ms`** | 默认无损 FP8 DFlash2 + 共享 `lm_head` |
| **`BATCH4 DEC1`**（`B=4, blk=1, T=4`） | `20.22 ms` (`198 agg`) | **`19.39 ms` (`206 agg tok/s`)** | 单 CTA 融合 MoE TopK+Scatter + `v8` GateUp |
| **`BATCH4 VER4 + DF4`**（`B=4, blk=4, T=16`） | `31.54 + 4.03 = 35.57 ms` | **`31.04 + 4.18 = 35.22 ms`** | FP8 DFlash2 比 NVFP4 快 `1.1 ms`；`COMMIT4=2.30 ms` 隐藏 |
| **`BATCH4 VER8_G / VER8_STOCH`**（`B=4, T=32`） | `56.67 / 57.16 ms` | **`55.12 / 55.56 ms`（仅 `+0.43 ms` GPU topk）** | `DF8` 降至 **`8.71 ms`**（`-1.97 ms`） |
| **`BATCH8 DEC1`**（`B=8, blk=1, T=8`） | — | **`25.94 ms` (`308 agg tok/s`)** | `8×262K` 原生静态图（达 `96–98%` DRAM 极限） |
| **`BATCH8 VER4 + DF4` / `VER6 + DF6`** | — | **`66.77 ms` / `76.66 ms`** | `cuBLASLt M>=48` 使 `VER6` 从 `79.96→66.25 ms`（`-17.1%`） |
| **`BATCH8 VER8_G / VER8_STOCH`**（`B=8, T=64`） | — | **`76.72 / 77.56 ms`（`+0.84 ms` GPU topk）** | `DF8 = 10.78 ms` + `T<=64` 融合 MoE 路由 |

### 6. 精度、开源基准测试与稳定性验收

| 校验 / 实网指标 | 实测结果 |
| --- | --- |
| **OpenAI HumanEval 全套 164 题实跑单测**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`154 / 164 = 93.90% Pass@1`**，单流均速 **`210.7 tok/s`** |
| **GSM8K 100 题数学推理**（关闭思考, `temp=0.0`, FP8 DFlash2 + LoRA） | **`98 / 100 = 98.0% Exact Match`**，单流均速 **`164.7 tok/s`** |
| **`--test-kernels`**（58 项 `sm_110a` PTX / `tcgen05` / MMA / WY / QSA / NVFP4 / GPU Penalties / HC4 `v2` 单测） | **58/58 全过**，0 编译警告，0 寄存器溢出 |
| **`--test-parity`**（贪心 DFlash2 开 vs 关）与 **`--test-batch4`**（`blk=8`） | **100% 位级一致**（11/11 单流，4/4 并发槽位与单流逐位一致） |
| **`--test-prefix-cache`**（7 项：对齐 Tip、非对齐 `pos%4==1`、Anchor 重试、断连续传、Dense 精确、**跨槽 D2D 克隆**、**三级驱逐保护**） | **7/7 全过**，`max_logit_diff = 0.000000`，`cos = 1.00000000` |
| **QSA 稀疏索引 Top-512 召回率**（默认 `IDX=6`） | **`100.00%`（512/512）**，与全量 BF16 逐位一致；`tcgen05` Flash V4 为全 FP32 TMEM 累加（`max_err = 0.00073`） |
| **20.9K 多轮前缀缓存 TTFT** | 直连 `5.44 s → 0.177 s`（**`30.7×`**）；经网关 `4,847 ms → 98 ms`（**`49.5×`**） |
| **Claude Code 多小时真实编程负载**（`112K–173K` 长上下文，300+ 轮） | 缓存命中率 **`96.8%–99.2%`** · `pf_p50 = 356–574 ms` · `/health 7.8–11.3 ms` · `0` nvmap/OOM 报错 |

---

## Thor HugePages 内存页配置挡位（DRIVE OS 必看）

在 NVIDIA DRIVE OS RT 内核（`58.68 GiB` 可用统一内存，`2 MiB` 标准 HugePage）上，`nvmap_page_pool` 分配显存后不会主动归还主机内存。**运行前必须通过 `vm.nr_hugepages` 划定 GPU 显存上限**，否则长上下文推理可能挤占主机内存触发系统 OOM。

下表给出不同并发与上下文挡位对应的**精确 HugePages 页数与内存预算**：

| 挡位场景 | 并发 × 上下文 | 推荐 `vm.nr_hugepages` | GPU 分区大小（`2 MiB/页`） | 引擎 GPU 占用（含权重+DFlash2+KV） | GPU 余量 | 推荐 `PICO_PLE_CACHE_MB` | 主机 `MemAvailable` 余量 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **轻量单路**（内存充裕） | `1 × 262,144` | **`16384`** | `32.00 GiB` | `~23.8 GiB` | `~8.2 GiB` | `2048`（默认） | `~23 GiB` |
| **默认推荐（生产首选）** | **`4 × 262,144`**（`1.05M` 总位置） | **`21760`** | **`42.50 GiB`** | **`33.01 GiB`**（`2 Tip + 4 Anchor`） | **`7.66 GiB`** | `2048`（默认） | **`~13.0 GiB`** |
| **满载高并发（2M+ 上下文）** | **`8 × 262,144`**（`2.10M` 总位置） | **`24576`** | **`48.00 GiB`** | **`~45.19 GiB`**（自动 `1 Tip + 1 Anchor`） | **`2.81 GiB`** | **`1024`**（强烈建议） | **`~7.3 GiB`** |

一键应用内存页配置（以默认 `4×262K` 为例，切换 `8×262K` 改为 `24576`）：

```bash
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
# 查看当前生效页数与剩余主机内存：
cat /proc/sys/vm/nr_hugepages && free -h
```

---

## 一键喂给 Coding Agent 自动部署（Prompt）

如果你在 NVIDIA DRIVE Thor 上使用 **Claude Code / Codex / OpenClaw / Cursor** 等任意具备终端权限的 Coding Agent，可直接复制下面整段提示词发给它，即可自动完成 **拉取 `v0.2.1` → 配置 HugePages → 下载权重 → 编译自测 → 启动并验收 HTTP 服务**：

```text
请在这台 NVIDIA DRIVE Thor（sm_110a）机器上自动部署并验收 pico-thor-qwen4 v0.2.1 推理服务（Qwen4-35B-A3B-NVFP4 + DFlash2），按以下步骤执行并每步校验结果：

1. 检查环境：确认 nvidia-smi / CUDA（支持 sm_110a）、g++、python3、可用磁盘空间（权重需 ~25 GB）及总内存（free -h）。
2. 拉取代码：
   git clone --branch v0.2.1 https://github.com/tu95/pico-thor-qwen4.git
   cd pico-thor-qwen4
   pip install -r requirements.txt
3. 下载原始 Hugging Face Safetensors 权重（无需任何转换）：
   mkdir -p models
   huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir models/Qwen4-35B-A3B-NVFP4
   huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir models/Qwen4-35B-A3B-Dflash2
   # （可选：如需无审查 LoRA 再下载 OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA）
4. 配置 Thor HugePages（DRIVE OS 关键步骤）：
   - 默认推荐 4x262K 并发：sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh
   - 如需 8x262K 高并发：sudo PICO_HUGEPAGES=24576 ./ensure_hugepages.sh（并在启动时加 PICO_MAX_SLOTS=8 PICO_PLE_CACHE_MB=1024）
   - 如仅需 1x262K 轻量模式：sudo PICO_HUGEPAGES=16384 ./ensure_hugepages.sh（启动加 PICO_MAX_SLOTS=1）
   检查 cat /proc/sys/vm/nr_hugepages 确认生效。
5. 编译与自测（保持 100% 无损默认 BF16 索引与原精度 DFlash2）：
   make -j$(nproc)
   ./build/pico-qwen4 --test-kernels
   ./build/pico-qwen4 --model models/Qwen4-35B-A3B-NVFP4 --dflash2 models/Qwen4-35B-A3B-Dflash2 --dense-dtype fp8 --kv-dtype fp8 --test-parity --max-tokens 128
   确认 58/58 内核自测和 DFlash2 100% 逐位一致全部 PASS。
6. 安装并启动生产 systemd 服务（默认 4x262K，监听 8000 端口）：
   PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
   PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
   PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 PICO_PORT=8000 \
   ./install_service.sh
   （如果 CUDA/Python 在自定义目录，请一并传入 PICO_EXTRA_PATH、PICO_EXTRA_LD_LIBRARY_PATH、PICO_PYTHON。）
7. 最终验收：
   curl -s http://127.0.0.1:8000/health
   python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking
   向我汇报服务状态、HugePages/内存余量与实测速度。
```

---

## 手动部署指南（NVIDIA DRIVE Thor）

### 1. 环境准备

- **硬件**：NVIDIA DRIVE Thor（Blackwell `sm_110a`，64 GiB 统一内存可满跑 `4×262K` 或 `8×262K`）
- **编译链**：CUDA 12.8+ / 13.x（支持 `sm_110a`）、`g++`（C++20 + OpenMP）
- **Python 依赖**：仅需 `tiktoken`（无需 PyTorch / `transformers`）：

```bash
pip install -r requirements.txt
```

### 2. 下载原始 HF Safetensors 权重（无需任何转换）

```bash
mkdir -p models
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local-dir models/Qwen4-35B-A3B-NVFP4

# 强烈推荐：DFlash2 投机草稿模型（单流解码提速 ~2x，100% 贪心逐位一致）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir models/Qwen4-35B-A3B-Dflash2

# 可选：秩-2 正交消融 LoRA（仅占 416 KiB 显存，通过 PICO_LORA_DIR 一键开关）
huggingface-cli download OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA \
  --local-dir models/Qwen4-35B-A3B-Uncensored-LoRA
```

### 3. 编译与内置自测

```bash
make -j$(nproc)

# 1) 58 项内核单元测试（无需权重）
./build/pico-qwen4 --test-kernels

# 2) 验证 DFlash2 100% 贪心逐位一致
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-parity --max-tokens 128

# 3) 验证 7/7 GPU 前缀缓存（含跨槽 D2D 克隆与三级驱逐保护，0.000000 误差）
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --test-prefix-cache

# 4) 运行分模块 CUDA Graph 耗时剖析（B=1 / B=4 / B=8 + PREFILL_2048）
./build/pico-qwen4 \
  --model models/Qwen4-35B-A3B-NVFP4 \
  --dflash2 models/Qwen4-35B-A3B-Dflash2 \
  --dense-dtype fp8 --kv-dtype fp8 \
  --max-slots 8 --max-context 4096 --profile
```

### 4. 配置 HugePages 并启动服务

```bash
# 1) 按上表预留 HugePages（默认 4x262K -> 21760；8x262K -> 24576）
sudo PICO_HUGEPAGES=21760 ./ensure_hugepages.sh

# 2) 前台启动调试
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_DENSE_DTYPE=fp8 PICO_KV_DTYPE=fp8 \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_PORT=8000 \
./serve-qwen4.sh

# 3) 或一键安装为 systemd 生产常驻服务（含 wait -n 看护、开机 HugePages 守卫与 journald 64M 封顶）
PICO_MODEL_DIR="$PWD/models/Qwen4-35B-A3B-NVFP4" \
PICO_DFLASH2_DIR="$PWD/models/Qwen4-35B-A3B-Dflash2" \
PICO_MAX_SLOTS=4 PICO_MAX_CONTEXT=262144 PICO_HUGEPAGES=21760 \
./install_service.sh
```

*（开启 `8×262K` 时只需把上述参数替换为 `PICO_MAX_SLOTS=8 PICO_HUGEPAGES=24576 PICO_PLE_CACHE_MB=1024`；若需开启可选 LoRA 追加 `PICO_LORA_DIR="$PWD/models/Qwen4-35B-A3B-Uncensored-LoRA"`；若 CUDA / Python 位于非默认路径可指定 `PICO_EXTRA_PATH`、`PICO_EXTRA_LD_LIBRARY_PATH`、`PICO_PYTHON`。）*

### 5. 接口调用与复现测速

```bash
# 健康检查
curl http://127.0.0.1:8000/health

# OpenAI /v1/chat/completions（亦支持 /v1/responses 与 /v1/responses/input_tokens）
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "用 C++17 写一个 LRU 缓存。"}],
    "max_tokens": 512,
    "stream": true
  }'

# 直连 Claude Code（Anthropic /v1/messages + /v1/messages/count_tokens）
export ANTHROPIC_BASE_URL="http://127.0.0.1:8000"
export ANTHROPIC_API_KEY="local-thor"
export ANTHROPIC_MODEL="qwen4-35b-a3b"
claude

# 复现标准化 HTTP 测速
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --out bench_think.json
python3 scripts/thor_bench.py http://127.0.0.1:8000/v1 qwen4-35b-a3b --no-thinking --out bench_nothink.json
```

---

## 核心架构与工程特性

1. **Blackwell `sm_110a` 第五代 `tcgen05` UMMA + TMEM Flash-Sparse-4 V4（`src/kernels/qsa.cu`）**：
   - 全 FP32 TMEM 累加、2-tile Producer 流水预取、零哈希零排序直接 Union 构建（`16.0 ms → 1.66 ms`）与 100% 位级精确 BF16 Lazy Tiled Indexer，彻底消除 `L > 2048` 漂移；260K 解码新增 256-bit `v8` MMA 评分核 + 8 元素/线程无分歧基数 Top-512 选择器（同步栅栏从 `2,048 → ~35`）。
2. **4 流 L2 常驻 `tcgen05` NVFP4 MoE + `v8` 融合解码（`src/kernels/moe_nvfp4.cu`）**：
   - Prefill 采用 4 流并发 `tcgen05` NVFP4 + 融合共享专家；Decode/Verify（`T=1..64`）采用单 CTA 融合 TopK8+Count+Prefix+Scatter、原生 256-bit `v8` GateUp 与零原子确定性树状规约。
3. **2 GiB 2-Way PLE 用户态缓存 + 真异步 Layer-0 重叠预取（`src/safetensors.cpp`, `src/engine.cu`）**：
   - Layer-1 巨型 PLE n-gram 表通过 `O_DIRECT` + 4 KiB 页合并回填 + 线程数限流实现 **0 显存占用**；Prefill 期间 `ple_prefetch_th` 提前在 `forward_target()` 前启动，将每 chunk 的 NVMe I/O 隐藏到 `0.0–0.1 ms`。
4. **精确 FP32 2-Row `v8.u32` GDN WY-8 & 128-CTA 持久 Chunk-64 Prefill（`src/kernels/gdn.cu`）**：
   - 单遍流式读写 FP32 `S_state`（`3.8e-6` 误差），兼顾速度与 DFlash2 接受长度。
5. **生产级连续批处理守护进程与网关（`src/main.cu`, `server.py`）**：
   - 支持 `B=1..8` 全槽位排列静态拆分 CUDA Graph、自适应 DFlash2 步长（`PICO_BATCH_BLK={auto,1,4,6,8}`）、GPU 端精确 Radix Top-K 与重复/频率/存在惩罚采样、跨槽 D2D 前缀克隆 + 三级驱逐保护、`BREQ` 零拷贝二进制 IPC、4s SSE 心跳与客户端断连秒级取消。

---

## 仓库目录

```text
pico-thor-qwen4/
├── assets/banner.png          # 项目主视觉头图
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
│       └── dflash2.{cuh,cu}   # 5 层 DFlash2 草稿器 + Split-14 注意力 + CandidateSelector
├── server.py                  # OpenAI（Chat/Responses）& Anthropic 异步 HTTP 服务
├── serve-qwen4.sh             # 双进程看护脚本（pico-qwen4 + server.py, wait -n）
├── ensure_hugepages.sh        # Thor HugePages 内存页与 journald 上限启动守卫
├── install_service.sh         # 幂等 systemd 生产服务安装脚本
├── scripts/thor_bench.py      # 标准化端到端 HTTP 流式测速脚本
└── requirements.txt           # tiktoken>=0.7.0
```

---

## 持续优化与规划（Roadmap / TODO）

本项目仍在持续高频优化中，接下来计划重点研究与推进以下方向：

- [ ] **调研 [`Piggy12/Qwen4-35B-A3B-dmtp`](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp)**（尚未开始研究）：后续将深入研究该 DMTP 方案，评估其对 Thor 平台推理速度、投机接受率与实际可用性是否有进一步提升。
- [ ] **调研 [`0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B`](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B)**（尚未开始研究）：后续将评估该 Loop4-HC 架构变体在推理速度、上下文质量与端侧可用性方面的收益与适配可行性。
- [ ] **`8 × 262K` 高并发长稳压测与多槽动态调度进一步压榨**：结合 `24576` HugePages 与低内存占用策略验证多小时高并发混合负载。

---

## 致谢（Acknowledgements）

- 特别致谢 **[`Picom-code/pico-dgx-ds4`](https://github.com/Picom-code/pico-dgx-ds4)**！本项目正是参考 `pico-dgx-ds4` 的纯 CUDA / 零框架设计理念与工程架构，针对 NVIDIA DRIVE Thor（Blackwell `sm_110a`）与 Qwen4-35B-A3B 深度定制打造出来的。
- 感谢 [`RadixArk`](https://huggingface.co/RadixArk) 发布的 `Qwen4-35B-A3B-NVFP4` 与 `Qwen4-35B-A3B-Dflash2` 开源权重，以及 [`OpenUncensored`](https://huggingface.co/OpenUncensored) 提供的可选正交消融 LoRA。

---

## 开源协议

[MIT](LICENSE)
