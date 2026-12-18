# Qwen3-VL-4B SM120 vLLM Inference Optimization & Safety Audit

面向爬壁机器人端侧视觉避障场景（640×360 原图、XGrammar 结构化 JSON 输出、与 ROS 2 / Gazebo 共享 16 GB 显存），在 **NVIDIA RTX 5060 Ti 16 GB（Blackwell SM120, 448 GB/s）** + **vLLM 0.33.0** + **PyTorch 2.14.0+cu130** + **CUDA 13.0** 上对 `Qwen3-VL-4B-Instruct` 进行端到端推理加速、微观算子剖析、混合精度权重手术与检测精度安全门禁审计。

## 核心成果速览

- **Decode 速度提升 1.93×**：20 帧冷图定长 64 token 基准下，TPOT 由 `15.13 ms/tok`（FP8 Eager）降至 **`7.85 ms/tok`（-48.1%）**，端到端延迟由 `1,069.60 ms` 降至 **`591.70 ms`（-44.7%）**，Prefill 由 `64.20 ms` 降至 **`41.90 ms`**。
- **显存占用降低 2.17 GB**：整卡峰值显存由 `10,975 MiB` 压至 **`8,749 MiB`（-2,226 MiB）**，为同机 ROS 2 / Gazebo 仿真与控制系统留出充足余量。
- **精准算子手术（`lm_head` -54%）**：通过 PyTorch Profiler 定位 NVFP4 主干下未量化 `lm_head` BF16 GEMV 占比飙升至 **21.16%**；解绑 `tie_word_embeddings` 并逐通道 FP8 E4M3 离线量化、锁定 `marlin::Marlin` 专用 GEMM，将单次 `lm_head` 耗时由 `1.98 ms` 压至 **`0.91 ms`**，普通障碍物真值命中从 `6/17` 提升至 **`8/17`**（未匹配框 `6 → 5`）。
- **截获两类高隐蔽精度退化**：建立「Schema 100% 通过 ≠ 检出正确」的逐框/IoU 安全门禁，拦截了 **N-gram 投机解码（k=5，6/10 帧漂移最高 180 px）** 与 **XGrammar `disable_any_whitespace=true`（OOD 致命中率由 8/17 跌至 5/17）** 两类看似提速实则伤精度的方案。

---

## 实验环境与测试口径

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti 16 GB（Blackwell SM120，448 GB/s） |
| 推理框架与底包 | vLLM 0.33.0 · PyTorch 2.14.0+cu130 · CUDA 13.0 |
| 模型与任务 | `Qwen3-VL-4B-Instruct` · XGrammar 结构化 JSON（`facade_obstacles`） |
| 评测集 | 20 张 640×360 真实冷帧（0 图像缓存命中，消除 Prefix/Image Cache 虚高） |
| 精度口径 | 同类别、IoU ≥ 0.5 计普通障碍物真值命中（共 17 个）；格栅单列「框到就算 / 类别正确」双口径 |

---

## 一、定长 64 Token 算子与量化性能对比（P50 / P95）

同一批 20 张 640×360 冷帧，消除首帧 XGrammar 编译尖峰后测量：

| 方案 | Prefill (ms) | TTFT (ms) | TPOT (ms/tok) | E2E (ms) | 峰值显存 (MiB) |
|---|---:|---:|---:|---:|---:|
| FP8 Eager（基线） | 64.20 / 64.56 | 76.09 / 77.80 | 15.13 / 15.72 | 1069.60 / 1100.33 | 10,975 |
| FP8 Graph（`torch.compile` + `FULL_AND_PIECEWISE`） | 62.29 / 63.95 | 69.78 / 72.20 | 12.18 / 12.23 | 886.31 / 889.70 | 10,183 |
| W4A16 Marlin（INT4 group-32） | 75.39 / 76.56 | 83.10 / 84.56 | 8.36 / 8.54 | 652.97 / 657.52 | 8,757 |
| NVFP4 CUTLASS（W4A4 group-16） | 44.79 / 46.63 | 52.53 / 55.29 | 8.92 / 9.02 | 656.91 / 661.33 | 8,703 |
| **NVFP4 CUTLASS + FP8-Marlin `lm_head`** | **41.90 / 42.52** | **50.21 / 50.85** | **7.85 / 7.88** | **591.70 / 597.25** | **8,749** |

---

## 二、自然输出延迟与检测质量审计

| 方案 | 总 Token | 自然 E2E P50/P95 (ms) | Schema 通过 | 普通障碍命中 | 未匹配框 | 格栅框到（类别正确） | 峰值显存 (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| FP8 Eager | — | — | 20/20 | 5/17 | — | — | 10,975 |
| FP8 Graph | — | — | 20/20 | 6/17 | — | — | 10,183 |
| W4A16 Marlin | 528 | 273.40 / 723.75 | 20/20 | 4/17 | — | — | 8,757 |
| NVFP4 CUTLASS | 636 | 403.17 / 812.24 | 20/20 | 6/17 | 6 | 2/3 (1/3) | 8,703 |
| NVFP4 + FP8-Marlin `lm_head`（默认 JSON） | 989 | 477.61 / 1046.31 | 20/20 | **8/17** | **5** | 2/3 (1/3) | 8,749 |
| NVFP4 + FP8-Marlin `lm_head`（紧凑 JSON） | 598 | 364 / 447 | 20/20 | 5/17 | 7 | 2/3 (1/3) | 8,647 |

---

## 三、关键工程归因与调优路径

### 1. 启动预热与图优化（Eager → Graph）
- 定位 XGrammar 首次编译 JSON Schema 引入 **`1,666.1 ms`（+1,597.3 ms）** 冷启动尖峰，通过服务启动期预热完全消除。
- 移除 `--enforce-eager` 启用 `torch.compile` + `FULL_AND_PIECEWISE` CUDA Graph，定长 TPOT 降 **19.5%**（`15.13 → 12.18 ms/tok`），P95 抖动压缩至 **`0.05 ms`**，显存降低 `792 MiB`。

### 2. 微观算子剖析与证伪（PyTorch Profiler）
- 排查 `nsys 2024.6.2` 丢失 CUDA 13.0 Kernel 事件的问题后，切换至 vLLM PyTorch Profiler 采集 FP8 Graph 阶段 **109,836** 次 Kernel：
  - GPU 活跃度达 **96.6%**，不存在显著 Host 调度气泡；
  - **70.85%** 耗时集中于 `CUTLASS SM120 FP8 GEMM`，**14.68%**（`1.98 ms/call`）在 CUDA Graph 外的未量化 `lm_head` BF16 GEMV；
  - 融合 Norm + SiLU 算子仅占 **2.83%**，直接证伪了“手写 Norm 融合算子能大幅提速”的直觉假设。

### 3. SM120 低比特对决与 `lm_head` 混合精度手术
- **W4A16-Marlin vs NVFP4-W4A4 CUTLASS**：W4A16 虽将 Decode 压到 `8.36 ms`，但反量化开销导致 Prefill 退化至 `75.40 ms` 且障碍物命中跌至 `4/17`；SM120 原生 NVFP4（`CutlassNvFp4LinearKernel`）将 Prefill 压到 `44.79 ms` 并维持 `6/17` 命中。
- **`lm_head` 瓶颈突显与手术**：主干切到 NVFP4 后，未量化 `lm_head` 占比从 14.68% 飙升至 **21.16%（379.30 ms）**。通过解绑 `tie_word_embeddings=false` 并将 `lm_head` 离线量化为逐通道 FP8 E4M3，排除默认 Humming 后端编译故障后锁定 `marlin::Marlin` FP8 专用 GEMM，一帧 64 次 head 调用平均耗时由 `1.98 ms` 降至 **`0.91 ms`（-54%）**。

### 4. 自然输出变长归因与安全门禁审计
- **为何混合版定长快 12% 但自然输出中位耗时反涨 18%**：拆解多出的 353 个 token 发现，框数未变的 17 帧净增 222 token（占 **63%**），几乎全来自多行缩进与坐标分行输出，而非重复误检。
- **被安全门禁拦截的两类“伪优化”**：
  - `N-gram (k=5)` 投机解码：多目标场景 TPOT 可达 `7.59 ms/tok`，但 6/10 帧坐标发生漂移（最大偏差 **180 px**）；
  - `XGrammar disable_any_whitespace=true`：强制紧凑 JSON 使 token 减少 40%（`989 → 598`）、自然 E2E P50/P95 降至 `364 / 447 ms`，但分布外格式约束导致第 2 帧漏框、第 2/17 帧 IoU 跌破 0.5（`0.51 → 0.36 / 0.39`），普通障碍物命中由 `8/17` 跌至 `5/17`。

---

## 仓库目录结构

```text
qwen3vl-sm120-vllm-opt/
├── README.md
├── .gitignore
├── configs/
│   ├── facade_obstacles_schema.json     # XGrammar 结构化输出 Schema
│   └── lmhead_fp8_quant_config.json     # 混合精度权重配置（不含大模型权重文件）
├── scripts/
│   ├── launch_vllm_*.sh                 # FP8 Eager / Graph / W4A16 / NVFP4 / 混合版启动脚本
│   ├── quantize_lmhead_fp8.py           # tie_word_embeddings 解绑与逐通道 FP8 E4M3 量化脚本
│   ├── bench_fixed64.py                 # 20 冷帧定长 64 token 压测脚本
│   ├── bench_natural_audit.py           # 自然输出延迟、token 拆解与逐框 IoU 审计脚本
│   └── profile_vllm_torch.py            # PyTorch Profiler 采集与 Kernel 归因分析脚本
├── results/
│   ├── comparison.csv                   # 定长与自然输出汇总对照表
│   ├── compact_comparison.csv           # 默认 JSON vs 紧凑 JSON 消融对比表
│   └── head_profile.json                # lm_head marlin::Marlin 64 次调用 trace 统计
└── docs/
    └── profiling_notes.md               # nsys 13.0 兼容排查与 Humming 后端隔离记录
```
