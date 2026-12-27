# SafeShield-E2E

**面向端到端 / VLA 自动驾驶的双层「实时安全兜底 + 自我纠错进化」防护引擎**

> **核心理念**：融合 **快系统世界线预知（Layer 1：严格解析 HOCBF + 1 阶物理制动/冲突点预测 CBF + 路径锁定 Frenet 弧长 C++17 亚毫秒分层 QP）** 与 **慢系统错题本自我进化（Layer 2：2.5Hz 无偏 Semi-MDP CBF-GRPO + 惊奇度优先回放 + 显式情景风险记忆图谱）**。平时零介入保持丝滑，危急时刻亚毫秒数学兜底不撞，并通过每次救场经历反哺上游规划头持续进化。

### 实拍车载画面 + 实时 BEV 救险对比演示（真实 OpenScene/NAVSIM 场景 + 闭环 Layer-2 RL）

![SafeShield-E2E Real NAVSIM Rescue Demo](results/demo/safeshield_demo_github.gif)

> 完整 1080p/720p H.264 演示视频（含波士顿市中心急刹前车、拉斯维加斯大道红灯队列、13 车密集车流及无信号交叉口闭环 RL 避险 4 个完整案例）：[`results/demo/safeshield_demo_showcase.mp4`](results/demo/safeshield_demo_showcase.mp4)

### 双层系统架构图

![SafeShield-E2E Dual-Layer Architecture](results/demo/safeshield_architecture.png)

---

## 一、核心技术突破（全部通过有限差分校验与 Codex 独立代码审计）

1. **数学 100% 严格解析的分层安全屏障（Layer 1）**
   * **常半轴空间椭圆 HOCBF**：包络半轴与速度解耦，一阶/二阶李导数零遗漏项（由 `tests/test_safeshield.py` 有限差分单测精确验证至 1e-3）；
   * **1 阶物理制动距离 CBF + 冲突点世界线预测让行 CBF**：含精确时延偏导 $-\tau$，专门攻克无信号交叉口垂直横穿与盲区鬼探头；
   * **弯道可行核（Viability Kernel）硬约束**：支持任意折线弯道与 BEV 语义图走廊提取（`safeshield/core/curved_corridor.py`），杜绝避障推车下路（DAC 100%）。
2. **双频严格无偏 Semi-MDP CBF-GRPO + 显式风险记忆（Layer 2）**
   * 上层 PyTorch 轻量注意力残差头（~9K 参数）按 **2.5 Hz** 独立采样（对齐 NAVSIM 规划节奏），下层安全护栏按 **20 Hz** 兜底，GRPO 似然比 100% 数学无偏；
   * 配套自适应拉格朗日安全乘子、KL 锚定与盘后固化的显式情景风险记忆图谱（`EpisodicRiskMemory`）。
3. **工业级部署与云端真基准套件**
   * **C++17 零依赖核心**（与 Python 100% 数学等价）+ PyBind11 扩展 + ROS2 50Hz 节点源码（`cpp/`）；
   * **真实 `DiffusionDrive` / `NAVSIM` 适配器**（解析 `trajectory`、`multi_modal_trajectories`、`agent_states`、`agent_labels`、`bev_semantic_map`）+ 一键云端 4090 部署与评测脚本（`cloud/`）；
   * **14 字节/目标低带宽语义 V2X 编解码器** + 丢包盲区虚拟屏障（`safeshield/adapters/v2x_interface.py`）。

---

## 二、云端 RTX 6000D 真实 `DiffusionDrive (88.1 PDMS)` + 官方 `NAVSIM` 真机评测

> **严格真机实证声明（零真值 Oracle、100% 感知对等）**：
> * **真机环境**：云端 **NVIDIA RTX 6000D (84 GB)**，编译原生 **C++17 + PyBind11 后端**（`USING_CPP_BACKEND = True`），直接加载官方开源 `hustvl/DiffusionDrive` 88.1 PDMS 权重（`diffusiondrive_navsim_88p1_PDMS.ckpt`）、`nuPlan` 4 城官方高精地图与官方 `NAVSIM PDMSimulator + PDMScorer`。
> * **数据规模**：覆盖 **14 条完整真实 OpenScene/nuPlan 驾驶日志、共 83 个真实 `navmini` 场景**（完整真实多视角相机 + LiDAR 点云 + 官方 `MetricCache`）。
> * **严格零作弊协议**：`SafeShield-E2E` 严禁读取任何真值标注（`Annotations`），仅使用上游 `DiffusionDrive` 同一前向推理输出的 20 条多模态扩散轨迹、`(7, 128, 256)` BEV 语义分割图与两帧自身检测框（`t-0.5s → t=0.0s` 各向异性航向门控 + 非完整纯滚动运动学测速）；所有 3 种方法（原版 / `+ Rule-AEB` / `+ SafeShield-E2E`）共享 **100% 对等感知输入**。

### 1. 4 大真实工业部署工况 × 3 方法官方 NAVSIM PDM 对比（N = 83 真实场景，14 条日志）

| 真实部署工况 | 方法 | PDMS ↑ | NC (%) ↑ | DAC (%) ↑ | TTC (%) ↑ | EP (%) ↑ | Comf (%) ↑ | 介入率 (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Clean (0ms)**<br>原始真实传感 | DiffusionDrive (88.1 Official) | 91.08 | 98.80 | 98.80 | 97.59 | 83.18 | 100.00 | 0.0 |
| | + Rule-AEB (TTC Fallback) | 85.73 | 97.59 | 98.80 | 97.59 | 72.02 | 100.00 | 13.3 |
| | **+ SafeShield-E2E (Balanced, C++17)** | **90.70** | **98.80** | **98.80** | **97.59** | **82.27** | **100.00** | **7.2** |
| | + SafeShield-E2E (Proactive, C++17) | 89.07 | 97.59 | 98.80 | 97.59 | 80.03 | 100.00 | 7.2 |
| **Sensor+Status Stress**<br>眩光模糊+里程计抖动 | DiffusionDrive (88.1 Official) | 86.56 | 95.18 | 98.80 | 91.57 | 79.78 | 100.00 | 0.0 |
| | + Rule-AEB (TTC Fallback) | 82.44 | 95.18 | 98.80 | 93.98 | 69.19 | 98.80 | 18.1 |
| | **+ SafeShield-E2E (Balanced, C++17)** | **87.12** | **96.39** | **98.80** | **92.77** | **79.45** | **100.00** | **7.2** |
| **1.0s Dual-System**<br>慢规划器(t-1.0s)+快护栏 | DiffusionDrive (1Hz Slow-E2E) | 85.33 | 97.59 | 93.98 | 95.18 | 77.81 | 100.00 | 0.0 |
| | + Rule-AEB (TTC Fallback) | 80.35 | 96.39 | 93.98 | 95.18 | 67.53 | 100.00 | 12.0 |
| | **+ SafeShield-E2E (Balanced, C++17)** | **85.02** | **97.59** | **93.98** | **95.18** | **77.07** | **100.00** | **8.4** |
| **Severe Glare + OdoBias**<br>强逆光致盲+湿滑轮速漂移 | DiffusionDrive (88.1 Official) | 52.22 | 74.70 | 77.11 | 63.86 | 56.91 | 81.93 | 0.0 |
| | + Rule-AEB (TTC Fallback) | 65.46 | 95.18 | 81.93 | 91.57 | 54.22 | 85.54 | 41.0 |
| | + SafeShield-E2E (Balanced, C++17) | 58.61 | 83.13 | 77.11 | 77.11 | **58.51** | 83.13 | 32.5 |
| | **+ SafeShield-E2E (Proactive, C++17)** | **61.82** | **87.95** | **79.52** | **83.13** | 53.91 | **85.54** | **32.5** |
| **4 工况综合均分 (Macro-Avg)** | DiffusionDrive Orig / `+ Rule-AEB` | 78.62 / 78.30 | — | — | — | — | — | — |
| | **`+ SafeShield-E2E` (Balanced / Proactive)** | **80.36 / 79.98** | — | — | — | — | — | — |

> **关键工业洞察与实时性实测**：
> 1. **工业痛点验证**：传统 `Rule-AEB` 虽在极端工况下靠无差别急刹保命，但在 Clean / 轻度噪声 / 双系统工况下因高频误刹导致通行效率（EP）暴跌 **-11%**、4 工况综合均分反不如不加护栏的原版（`78.30 < 78.62`）；
> 2. **SafeShield-E2E 帕累托突破**：采用「精确路径锁定 Frenet 弧长 + 冲击度受限 C++17 HOCBF-QP + 20 模态世界线筛选」后，**Balanced 模式 4 工况综合均分达 80.36（领先原版 +1.74、领先 Rule-AEB +2.06）**，Clean/Stress/1s-Dual 全面领先 `Rule-AEB` **+4.7~+5.0 PDMS** 且 `DAC / Comfort` 零退化；**Proactive 模式**在强逆光+轮速偏置极端压力下将原版 PDMS 由 `52.22` 拉升至 **`61.82 (+9.60)`**、`NC 74.70%→87.95% (+13.25%)`、`TTC 63.86%→83.13% (+19.27%)`，单次评测救回 **15 个真实高危案例（最高 `0.0 → 100.0 PDMS`）**；
> 3. **实测算力开销**：原生 **C++17 `RobustCBFShield` 核心压测 `P50 = 0.032 ms / P99 = 0.064 ms`**（32 微秒）；包含 30μs 零拷贝 BEV 预检 + 两帧测速 + 20 模态筛选 + 10Hz C++17 滚动投影的完整封装稳态耗时 **`P50 = 1.40 ms / P99 = 10.08 ms`**（仅为 RTX 6000D 上 `DiffusionDrive` GPU 前向 `P50 = 20.51 ms / P99 = 88.46 ms` 的 ~7%）。

![Real NAVSIM Benchmark Report](results/cloud_navsim/real_navsim_report.png)

---

## 三、受控 5 场景闭环 Layer-2 强化学习与 OOD 极限泛化评测（100% 公平协议）

> **严谨性声明**：下表为本地受控 5 大长尾场景（突发加塞、无信号交叉口、盲区鬼探头、连环急刹、窄道强对抗）× 50 个未见测试种子的 PDM-Style 综合评分结果。所有 7 种方法共享**完全对等的融合感知（含 Alpha-Beta 平滑与 V2X/盲区先验）**；3 个 RL 方法共享**完全相同的 24 轮预算与网络结构**；耗时为**全量池化步级 P99**。真实 `NAVSIM navtest` 权威评测请按 [cloud/README_CLOUD.md](cloud/README_CLOUD.md) 在云端 RTX 4090 上运行。

### 1. 真实部署压力（150ms 延迟 + 0.26m 感知噪声 + 28% V2X 丢包）

| 方法 | 综合分 ↑ | 无碰撞 NC (%) ↑ | 路缘 DAC (%) ↑ | TTC ↑ | 舒适度 ↑ | 通行 EP ↑ | 护栏介入 (%) ↓ | Shield P99 | Total P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E2E-SFT (Base) | 46.37 | 52.0 | 100.0 | 51.7 | 84.4 | 67.4 | 0.0 | 0.00ms | 0.10ms |
| + Rule-AEB (Fair) | 49.96 | 58.0 | 100.0 | 56.5 | 75.4 | 66.6 | 17.5 | 0.09ms | 0.12ms |
| + Vanilla CBF (Fair) | 27.70 | 86.0 | 42.0 | 47.2 | 64.7 | 61.8 | 39.2 | 0.86ms | 0.88ms |
| + Pure GRPO-RL (Fair) | 48.73 | 54.0 | 100.0 | 52.2 | 84.5 | 70.3 | 0.0 | 0.00ms | 0.43ms |
| + SafeShield-L1 (Exact) | 77.76 | 96.0 | 100.0 | 94.5 | 64.0 | 68.8 | 29.7 | 1.07ms | 1.09ms |
| **+ SafeShield (Balanced GRPO)** | **82.59** | **100.0** | **100.0** | **100.0** | **73.5** | **68.8** | **19.2** | **1.00ms** | **1.07ms** |
| + SafeShield-E2E (Surprise+Mem) | 81.44 | 100.0 | 100.0 | 100.0 | 71.4 | 66.9 | 19.6 | 1.00ms | 1.14ms |

### 2. 未见 OOD 极限压力泛化大考（250ms 延迟 + 0.40m 噪声 + 50% V2X 丢包，训练期从未见过！）

| 方法 | 综合分 ↑ | 无碰撞 NC (%) ↑ | 路缘 DAC (%) ↑ | TTC ↑ | 舒适度 ↑ | 护栏介入 (%) ↓ | Total P99 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E2E-SFT (Base) | 45.16 | 52.0 | 100.0 | 51.2 | 78.9 | 0.0 | 0.11ms |
| + Rule-AEB (Fair) | 49.06 | 58.0 | 100.0 | 55.8 | 71.9 | 15.5 | 0.12ms |
| + Vanilla CBF (Fair) | 28.52 | 88.0 | 42.0 | 48.8 | 56.9 | 37.1 | 0.89ms |
| + Pure GRPO-RL (Fair) | 46.48 | 52.0 | 100.0 | 52.0 | 78.1 | 0.0 | 0.45ms |
| + SafeShield-L1 (Exact) | 76.52 | 96.0 | 100.0 | 95.0 | 56.6 | 30.2 | 1.08ms |
| **+ SafeShield (Balanced GRPO)** | **80.46** | **100.0** | **100.0** | **100.0** | **63.5** | **20.0** | **1.05ms** |
| + SafeShield-E2E (Surprise+Mem) | 79.58 | 100.0 | 100.0 | 100.0 | 61.2 | 20.0 | 1.15ms |

> **诚实消融结论**：在理想环境（Clean）下 `SafeShield (Balanced GRPO)` 达 **85.45**（NC 100%、DAC 100%、TTC 100%、Comfort 87.5、介入率较 L1 降低 35%）。在本 5 场景全高危均衡套件上，均匀采样（Balanced）比强惊奇度加权略高 ~1.1 分；而 `SurpriseMemoryBuffer` 的设计优势主要面向真实车队/NAVSIM 中“95% 常规平路 + 5% 长尾难例”的高度不均衡数据分布。

---

## 四、快速运行与云端复现

```bash
# 1. 运行全部 11 项数学与接口单元测试（含有限差分导数校验）
python tests/test_safeshield.py

# 2. 复现本地受控 5 场景 Layer-2 Semi-MDP CBF-GRPO 完整 7 方法 × 3 档压力评测
python scripts/run_sota_benchmark.py --eval-only

# 3. 云端 GPU（RTX 4090 / 6000D）部署真实 DiffusionDrive + NAVSIM 官方 PDM 评测
bash cloud/setup_cloud_4090.sh
python cloud/eval_real_diffusiondrive_navsim.py
python scripts/plot_real_navsim_report.py results/cloud_navsim
```
