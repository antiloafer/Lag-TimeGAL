# Lag-TimeGAL

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![MNE-Python](https://img.shields.io/badge/MNE--Python-1.13%2B-0f766e.svg)](https://mne.tools/stable/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向头皮脑电（electroencephalography, **EEG**）的**滞后解析、空间去混叠与统计门控跨位置泛化解码框架**（Lag-Resolved, De-Aliased, and Statistically Gated Generalization Across Locations），基于 [MNE-Python](https://mne.tools/stable/) 构建。

> 在标准脑电分析流程中的位置：  
> **Raw EEG**（`V`，`head` 坐标系）→ **预处理**（带通滤波 + 双极 EOG-ICA 去眼动 + 平均参考 AvgRef / 表面拉普拉斯 CSD 双轨空间滤波）→ **Epochs**（基线校正，保留滞后保护边界）→ **解码**（`Lag-GAL` 滞后张量 + 时间平滑岭解码器 + 闭式并行置换与 FDR / 双向门控 + 双端 Haufe 对齐张量）→ **静态出版图与零后端交互看板**。

---

## 一、研究动机与核心创新

经典跨位置泛化（generalization across locations, **GAL**）及时间解析扩展（**TimeGAL**，Santos-Mayo et al., 2025；[MNE 官方教程](https://mne.tools/stable/auto_tutorials/machine-learning/60_gal_decoding.html)）将源电极 $i$ 在窗口 $[t_0, t_1]$ 学到的分类器直接测试在目标电极 $j$ 的同一时间窗（滞后 $\Delta\tau = 0$）。应用于头皮 EEG 时，存在四类方法学局限：

1. **零滞后容积传导混淆与延迟传播漏检**：容积传导（volume conduction）会在 $\Delta\tau = 0$ 造成邻近电极虚假高解码；而跨脑区毫秒级延迟传播在 $\Delta\tau = 0$ 下可能被漏检，甚至因双相事件相关电位（event-related potential, **ERP**）半周期错位被误判为“反极性耦合”（$\text{AUC} < 0.5$）。
2. **高共线性时序权重震荡与跨电极标准化偏移**：直接对相邻采样点拟合无时间结构正则化的分类器容易过拟合高频噪声；跨电极套用源电极逐点 `StandardScaler` 会引入幅值与基线形态偏移。
3. **硬编码阈值、单端偏置与多滞后极值上偏**：官方 TimeGAL 采用拍脑袋硬阈值（$\lvert\text{AUC}-0.5\rvert > 0.1$，$\lvert r\rvert > 0.25$）且仅乘以源端相关系数，缺乏多重比较统计门控，并存在虚假方向不对称。
4. **静态直线“毛线团”可视化局限**：重叠直线无法同时表达传播方向、滞后毫秒数、统计门控及双电极波形对齐机理。

**Lag-TimeGAL** 通过四个可逐项消融的核心模块解决上述问题：

| 模块 | 核心方法 | 解决的问题 |
| :--- | :--- | :--- |
| **1. 去混叠 + 滞后张量** | 双极 EOG 引导独立成分分析（**ICA**）+ 表面拉普拉斯电流源密度（current source density, **CSD**）+ 电极内全窗防偏移标准化（`WithinSensorScaler`）+ 三维滞后泛化张量 $G(i, j, \Delta\tau)$ | 抑制眼动与容积传导干扰，捕获跨脑区毫秒级延迟迁移，严格防止交叉验证折间数据泄露 |
| **2. 时间平滑岭 + 闭式精确置换** | 二阶时间差分正则化岭解码器 `TemporalSmoothRidge`（折内闭式广义交叉验证 GCV 自动选参）+ 与标签无关的闭式投影矩阵 $\mathbf P_{\text{tr}}$ 并行置换引擎 | 权重时间粗糙度降低约 **83%**；一次矩阵乘法并行求得全部置换权重，相比逐次重训加速约 **286×**，数值误差 $< 10^{-10}$ |
| **3. 机制解耦 + 去偏与双向 FDR 门控** | 最优滞后 $\tau_{ij}^{\ast}$、零滞后剥离增益 $\Delta_{\text{lag}}$、方向性滞后不对称指数（**DLA**）、去偏极值效应量、极性反转纠正、两阶段 Benjamini-Hochberg 错误发现率（**FDR**）与严格双向滞后一致性门控 | 将“零滞后共享”与“有向延迟传播”定量解耦，消除多滞后寻峰正偏置，剔除单向/同号矛盾伪边 |
| **4. 双端 Haufe 对齐张量 + 四联交互看板** | 基于 Haufe 等人（2014）前向时间激活模式的双端滞后对齐几何平均张量 $\text{Lag-TimeGAL}(i \to j, t)$ + 零后端纯静态交互网页（`web/lag-timegal/index.html`） | 消除单端偏置；支持按边下钻查看滞后调谐曲线、拖动 $\Delta\tau$ 滑块实时观察双电极波形重合以及 50–250 ms 动态回放 |

### 核心数学公式

**1. 时间二阶差分平滑岭解码器（`TemporalSmoothRidge`）**

$$
\min_{\mathbf{w} \in \mathbb{R}^L,\thinspace b} \frac{1}{N_{\text{tr}}}\left\lVert\tilde{\mathbf{X}}_ {\text{tr}}\mathbf{w} + b\mathbf{1} - \mathbf y_{\text{tr}}\right\rVert_2^2 + \lambda_1 \lVert\mathbf{w}\rVert_2^2 + \lambda_2 \lVert\mathbf D_2 \mathbf{w}\rVert_2^2
$$

其闭式解 $\mathbf{w} = \mathbf P_{\text{tr}}\mathbf y_{\text{tr}}$ 中的投影矩阵

$$
\mathbf P_{\text{tr}} = \left(\tilde{\mathbf{X}}_ {c}^\top \tilde{\mathbf{X}}_ {c} + N_{\text{tr}}\lambda_1\mathbf{I} + N_{\text{tr}}\lambda_2\mathbf D_2^\top \mathbf D_2\right)^{-1}\tilde{\mathbf{X}}_ {c}^\top
$$

**完全独立于标签 $\mathbf{y}$**，从而支持对 $B$ 次标签置换一次性计算 $\mathbf W_{\text{perm}} = \mathbf P_{\text{tr}}\mathbf Y_{\text{perm}}$。

**2. 滞后解耦指标**

$$
\tau_{ij}^{\ast} = \arg\max_{\Delta\tau} \left\lvert G(i, j, \Delta\tau) - 0.5 \right\rvert, \qquad \Delta_{\text{lag}}(i \to j) = \left\lvert G(i, j, \tau_{ij}^{\ast}) - 0.5 \right\rvert - \left\lvert G(i, j, 0) - 0.5 \right\rvert
$$

$$
\text{DLA}(i \to j) = \frac{1}{\lvert\mathcal{L}^+\rvert} \sum_{\Delta\tau > \delta_0} \left(\left\lvert G(i, j, +\Delta\tau) - 0.5 \right\rvert - \left\lvert G(i, j, -\Delta\tau) - 0.5 \right\rvert\right)
$$

**3. 双端 Haufe 滞后对齐张量（`compute_haufe_bi_timegal`）**

$$
\text{Lag-TimeGAL}(i \to j, t) = M_{\text{peak}}(i, j)\cdot \left(G(i, j, \tau_{ij}^{\ast}) - 0.5\right)\cdot \sqrt{\hat a_i(t)\cdot \hat a_j(t + \tau_{ij}^{\ast})}
$$

---

## 二、仓库目录结构

```text
.
├── scripts/
│   └── machine_learning/
│       ├── lag_timegal_core.py      # 核心算法库（TemporalSmoothRidge / WithinSensorScaler / Lag-GAL / 闭式置换 / FDR / Haufe）
│       ├── lag-timegal-sim.py       # 阶段一：已知真值的多源合成头皮 EEG 验证脚本（零下载）
│       └── lag-timegal-n170.py      # 阶段二：ERP-CORE N170 (sub-001) M0–M5 消融与 Web JSON 导出脚本
├── tests/
│   └── test_lag_timegal.py          # 10 项离线单元测试（数值精度、防泄露、输入不可变、四场景真值与去偏双向门控）
├── web/
│   └── lag-timegal/
│       └── index.html               # 零后端纯静态四联交互看板（无外部 CDN 依赖）
├── notes/
│   └── lag-timegal-validation.md    # 完整双阶段实验验证、消融对比与局限性分析报告
├── docs/
│   └── images/                      # README 与报告展示用精选静态图
├── requirements.txt                 # 最小运行依赖清单
├── LICENSE                          # MIT 开源协议
└── README.md
```

> 本地运行脚本生成的全部图像、指标 JSON 与交互数据包默认输出至 `figures/`（已在 `.gitignore` 中忽略，不会污染版本控制）。

---

## 三、安装与快速开始

### 1. 环境准备

依赖 **Python `>= 3.11`**（`mne>=1.13` 最低要求）；已验证基准环境：Python `3.14`、MNE `1.13.2`、NumPy `2.5`、SciPy `1.18`、Matplotlib `3.11`、scikit-learn `1.9`、pooch `1.9`、`pymatreader`（用于读取 EEGLAB `.set` 数据）、`threadpoolctl`。

```bash
# 推荐使用独立虚拟环境或 conda 环境（Python >= 3.11）
pip install -r requirements.txt
```

### 2. 运行离线单元测试（零下载）

```bash
python -m unittest discover -s tests -v
```

涵盖 10 项严格测试：闭式置换与逐次重训最大绝对误差 `< 1e-10`、交叉验证严格防数据泄露、输入 `mne.Epochs` / `numpy.ndarray` 不被原地修改、`mne.decoding.LinearModel` 兼容性、并列秩 ROC-AUC 精度、双端 Haufe 去单端偏置、去偏与双向门控，以及 4 个合成真值场景验收断言。

### 3. 阶段一：合成头皮 EEG 多场景真值验证（零下载）

```bash
python scripts/machine_learning/lag-timegal-sim.py
```

输出目录：`figures/lag-timegal-sim/`（包含 3 张静态图与 `metrics.json`）。支持 `--n-permutations`、`--seed`、`--output-dir` 参数。

### 4. 阶段二：真实头皮 EEG（ERP-CORE N170）消融实验

> **数据体积提示**：首次运行加 `--download` 参数将通过 `pooch` 自动下载单被试公开数据集 **ERP-CORE N170 `sub-001`**（约 **94 MB**，含 SHA-256 校验，来源 NEMAR `nm000132`），缓存至 MNE 默认数据目录。

```bash
# 首次运行（需下载约 94 MB 单被试公开数据）：
python scripts/machine_learning/lag-timegal-n170.py --download

# 本地已缓存后可直接离线复现：
python scripts/machine_learning/lag-timegal-n170.py
```

输出目录：`figures/lag-timegal-n170/`（包含 5 张出版级静态图、`metrics.json` 与交互看板数据包 `web_payload.json`）。

### 5. 启动零后端四联交互看板

完成阶段二脚本生成 `figures/lag-timegal-n170/web_payload.json` 后，在仓库根目录启动本地静态 HTTP 服务：

```bash
python -m http.server 8765 --bind 127.0.0.1
```

在浏览器访问：`http://127.0.0.1:8765/web/lag-timegal/index.html`。  
看板支持 `CSD + ICA (M5)` / `CSD (M4)` / `AvgRef` 三轨切换、去偏矩阵视图、边类型过滤、点击/悬停矩阵或头皮弧线联动刷新滞后调谐曲线、拖动 `Δτ` 滑块实时观察双电极 Haufe 模式/差异波重合，以及 `50–250 ms` 动态传播回放（空格键播放/暂停）。

---

## 四、最小 Python API 示例

核心模块 `scripts/machine_learning/lag_timegal_core.py` 可直接复用于任意二分类 `mne.Epochs` 或三维数组 `(n_trials, n_channels, n_times)`（单位 `V` 或 CSD `V/m²`）：

```python
import sys
from pathlib import Path
import mne
import numpy as np

sys.path.insert(0, str(Path("scripts/machine_learning")))
import lag_timegal_core as core

# 演示用最小合成 mne.Epochs 与二分类标签 y（实际使用时替换为已预处理且覆盖 [t0 - max_lag, t1 + max_lag] 的真实 Epochs）
rng = np.random.default_rng(42)
sfreq, tmin, n_trials, n_channels, n_times = 256.0, -0.2, 60, 6, 205
X_demo = rng.normal(0.0, 5e-6, size=(n_trials, n_channels, n_times))
y = np.array([0] * (n_trials // 2) + [1] * (n_trials - n_trials // 2))
info = mne.create_info([f"EEG{i:02d}" for i in range(n_channels)], sfreq=sfreq, ch_types="eeg")
epochs = mne.EpochsArray(X_demo, info, tmin=tmin, baseline=(-0.2, 0.0), verbose=False)

lag_res = core.compute_lag_gal(
    epochs,
    y,
    window=(0.05, 0.25),      # 源电极锚定特征窗 (s)
    max_lag_ms=60.0,          # 双向最大滞后 (ms)
    random_state=42,
    return_fold_artifacts=True,
)

# 基于闭式投影矩阵 P_tr 的并行精确置换检验
perm_res = core.fast_permutation_lag_gal(
    lag_res,
    y,
    n_permutations=200,
    random_state=42,
)

# 机制解耦 + 去偏效应量 + 两阶段 FDR 与双向滞后一致性门控
dec = core.decompose_lag_metrics(
    lag_res["lag_gal"],
    lag_res["lag_times_ms"],
    lag_samples=lag_res["lag_samples"],
    p_peak=perm_res["p_peak"],
    p_lag=perm_res["p_lag"],
    p_zero=perm_res["p_zero"],
    null_peak_mean=perm_res["null_peak_mean"],
    null_zero_mean=perm_res["null_zero_mean"],
    null_lag_gain_mean=perm_res["null_lag_gain_mean"],
    delta0_ms=8.0,
    alpha=0.05,
    bidir_tol_ms=20.0,
    require_bidirectional=True,
)

# 双端 Haufe 前向模式滞后对齐张量 Lag-TimeGAL(i -> j, t)
bi = core.compute_haufe_bi_timegal(
    lag_res["lag_gal"],
    dec["tau_star_samples"],
    dec["mask_peak"],
    lag_res["haufe_patterns"],
    best_lag_idx=dec["best_lag_idx"],
)

print("lag_gal shape:", lag_res["lag_gal"].shape)        # (C, C, n_lags)
print("lag_timegal shape:", bi["lag_timegal"].shape)   # (C, C, L)
print("FDR 显著边:", int(dec["mask_peak"].sum()), "有向延迟边:", int(dec["mask_directed_forward"].sum()))
```

---

## 五、实验结果摘要

完整实验配置、统计校准细节与诚实权衡讨论见 [双阶段验证与消融报告](notes/lag-timegal-validation.md)。

### 1. 阶段一：合成头皮 EEG 真值恢复（30 导 `colin27_1020`，256 Hz，200 试次，$B=500$）

| 合成场景 | 零滞后 AUC(0 ms) | 滞后峰值 AUC(τ*) | 估计滞后 τ* / 反向 τ* (ms) | 核心验收表现 |
| :--- | :---: | :---: | :---: | :--- |
| **场景 A：零滞后容积传导**（`Fz/FCz/F3/F4`） | `0.761` (`Fz→FCz`) | `0.761` | `0.00` | 额区 12 对全部归类为 `zero_lag_shared`，**额区误报有向边 `0/12`** |
| **场景 B：有向延迟传播**（`Oz→P8`, `+35 ms`） | `0.385` | `0.836` | **`+35.16`** / **`-35.16`** | 滞后误差 **`0.16 ms`**，全部检出有向边双向符号一致率 **`100%`** |
| **场景 C：假反极性陷阱**（`O1→P7`, `+40 ms`） | **`0.224`**（误判反相） | **`0.906`**（恢复同相） | **`+39.06`** / **`-39.06`** | 纠正零滞后双相波相移假反极性，误差 `0.94 ms` |
| **场景 D：纯噪声零假设校准**（随机标签） | `0.501` | `0.502` | — | **FDR 假阳性 `0/870 (0.00%)`**（原版硬阈值 $\lvert\text{AUC}-0.5\rvert > 0.1$ 产生 `7/870` 假阳性） |

多滞后扫描（$\tau_{\text{true}} \in \lbrace 0, 12, 20, 28, 35, 44, 52 \rbrace\text{ ms}$）正向估计平均绝对误差 **MAE = `2.46 ms`**（小于 1 个采样步长 `3.91 ms`）。

![阶段一合成真值恢复与四场景对比](docs/images/sim-ground-truth-recovery.png)

### 2. 阶段二：真实 EEG（ERP-CORE N170 `sub-001`，`face` vs `scrambled_face`）`M0`–`M5` 消融

| 模型 | 配置 | 单电极均值 / 最大 AUC | 去偏均值 \|E\| | 权重粗糙度 | 显著/阈值边 | 有向延迟边（正/反） | 双向一致率 | 1000 次置换耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M0** | 官方基线（AvgRef + LR + 零滞后硬阈值） | `0.596` / `0.757` | — | `0.62` | `245`（硬阈值） | — | — | `~537.5 s`* |
| **M1** | M0 + CSD 表面拉普拉斯 | `0.613` / `0.850` | — | `0.56` | `265`（硬阈值） | — | — | `~535.7 s`* |
| **M2** | M1 + `TemporalSmoothRidge` + `WithinSensorScaler`（零滞后） | `0.631` / `0.864` | `0.059` | `0.10` | `305`（硬阈值） | — | — | — |
| **M3** | M2 + Lag-GAL 全滞后张量（未加 FDR） | `0.631` / `0.864` | `0.058` | `0.10` | `558`（硬阈值） | `263`（未检验） | — | `~2630.4 s`** |
| **M4** | Lag-TimeGAL（CSD + 平滑岭 + 闭式置换 FDR 单向门控） | `0.631` / `0.864` | `0.058` | `0.10` | `298`（FDR） | `19`（正 `6` / 反 `13`） | `94.7%` | `9.18 s`（实测） |
| **M4b** | M4 + 去偏效应量 + 严格双向一致性门控（无 ICA） | `0.631` / `0.864` | `0.058` | `0.10` | `298`（FDR） | `15`（正 `4` / 反 `11`） | **`100.0%`** | 复用 M4 置换 |
| **M5** | **M4 + 双极 EOG-ICA 去眼动 + 去偏与双向门控** | **`0.631`** / `0.862` | **`0.066`** | **`0.09`** | **`365`**（FDR） | **`17`**（正 `4` / 反 `13`） | **`100.0%`** | **`7.65 s`**（实测） |

> 注：`*` 为基于 5 次零滞后逻辑回归实测外推；`**` 为 M3 全滞后朴素逐次重训 1000 次外推。`M4` 闭式并行置换相对 `M3` 朴素重训外推加速约 **`286×`**。在刺激前无任务基线窗 `[-200, 0] ms` 中，CSD 独立将短距离（`< 6 cm`）自发空间相关 `|r|` 由 `0.647` 压降至 `0.578`（`-10.7%`）。

| 静态毛线团基线 vs 有向滞后弧线流场 | 典型边下钻（`F3 → P9`）滞后调谐与波形对齐 |
| :---: | :---: |
| ![M0 vs M5 有向滞后弧线流场头皮图](docs/images/n170-directed-scalp-flow.png) | ![典型边滞后调谐与 Haufe/CSD 对齐](docs/images/n170-exemplar-edge-alignment.png) |

![M0–M5 消融综合对比与计算加速](docs/images/n170-ablation-summary.png)

---

## 六、方法学边界与使用说明

- **表观迁移 ≠ 突触因果**：头皮层 `Lag-TimeGAL` 量化的是多变量类别可分性的表观时间迁移与方向不对称性；若两脑区由共同深层源以不同潜伏期驱动，同样会出现非零滞后 $\tau^{\ast}$。
- **单被试演示边界**：阶段二真实 EEG 消融基于 `ERP-CORE N170 sub-001`（160 试次）作为可复现单被试基准；进行群体生理推断时应扩展至多被试组水平分析。
- **稀疏电极边界敏感性**：30 导稀疏阵列下的球面样条 CSD 对最外圈边缘电极（如 `C6`、`FP1/FP2`）更敏感，建议在 64 导及以上高密度数据上做进一步稳健性检验。

---

## 七、参考文献

- Santos-Mayo, A., Gilbert, F., Ahumada, L., Traiser, C., Engle, H., Panitz, C., Ding, M., & Keil, A. (2025). Decoding in the Fourth Dimension: Classification of Temporal Patterns and Their Generalization Across Locations. *Human Brain Mapping*.
- King, J.-R., & Dehaene, S. (2014). Characterizing the dynamics of mental representations: the temporal generalization method. *Trends in Cognitive Sciences*, 18(4), 203–210.
- Haufe, S., Meinecke, F., Görgen, K., Dähne, S., Haynes, J.-D., Blankertz, B., & Bießmann, F. (2014). On the interpretation of weight vectors of linear models in multivariate neuroimaging. *NeuroImage*, 87, 96–110.
- Kappenman, E. S., Farrens, J. L., Zhang, W., Stewart, A. X., & Luck, S. J. (2021). ERP CORE: An open resource for human event-related potential research. *NeuroImage*, 225, 117465.
- MNE-Python GAL / TimeGAL Tutorial: <https://mne.tools/stable/auto_tutorials/machine-learning/60_gal_decoding.html>

---

## 八、开源协议

本项目采用 **[MIT License](LICENSE)** 开源协议，与上游核心依赖（MNE-Python、NumPy、SciPy、scikit-learn 等 BSD-3-Clause 生态）完全兼容，便于学术研究、教学与工业界自由复用与二次开发。
