"""Lag-TimeGAL 核心算法库（滞后解析、去混叠与统计门控的脑电跨位置泛化框架）。

流程位置：Raw → 预处理（AvgRef 对照 / CSD 表面拉普拉斯去混叠）→ Epochs（基线校正，含滞后保护边界）
→ 解码（Lag-GAL 滞后张量 + 时间平滑岭解码器 + 闭式并行置换 + FDR 统计门控 + 双端 Haufe 对齐张量）。

单位与坐标系约定：
- EEG 电位数组内部单位为 ``V``（表面拉普拉斯 CSD 为 ``V/m²``），绘图时换算为 ``µV`` / ``µV/m²``；
- 时间单位为 ``s``（滞后网格与图注标注 ``ms``）；
- 电极坐标统一采用 ``head`` 坐标系（单位 ``m``），球面测地距离以 ``cm`` 输出。

主要导出接口：
- ``TemporalSmoothRidge``：二阶时间差分正则化岭解码器（sklearn / MNE LinearModel 兼容，支持折内 GCV 选参）
- ``WithinSensorScaler``：防数据泄露的电极内全窗标准化器
- ``compute_lag_gal``：计算三维滞后跨位置泛化张量 ``G(i, j, Δτ)`` 与折内闭式投影矩阵
- ``fast_permutation_lag_gal``：基于闭式投影矩阵 ``P_tr`` 的并行精确标签置换引擎
- ``decompose_lag_metrics``：计算 ``τ*``、``Δ_lag``、``DLA``、极性反转纠正及 ``mne.stats.fdr_correction`` 门控
- ``compute_haufe_bi_timegal``：Haufe 前向时间激活模式与双端滞后对齐几何平均张量 ``Lag-TimeGAL``

参考文档（MNE 1.13.2）：
- https://mne.tools/stable/auto_tutorials/machine-learning/60_gal_decoding.html
- https://mne.tools/stable/generated/mne.preprocessing.compute_current_source_density.html
- https://mne.tools/stable/generated/mne.stats.fdr_correction.html
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import time

import mne
import numpy as np
from scipy import linalg
from scipy.stats import rankdata
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
_CJK_FONT_CANDIDATE_PATHS = (
    FONT_PATH,
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
)
_CJK_FONT_CANDIDATE_FAMILIES = (
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "WenQuanYi Micro Hei",
    "PingFang SC",
    "Hiragino Sans GB",
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "Noto Sans CJK JP",
)

__all__ = [
    "FONT_PATH",
    "TemporalSmoothRidge",
    "WithinSensorScaler",
    "build_lag_grid",
    "compute_baseline_spatial_correlation",
    "compute_geodesic_distance_matrix",
    "compute_haufe_bi_timegal",
    "compute_lag_gal",
    "compute_sensor_2d_positions",
    "configure_chinese_font",
    "decompose_lag_metrics",
    "encode_binary_targets",
    "fast_permutation_lag_gal",
    "generate_stratified_permutations",
    "make_second_diff_matrix",
    "sort_channels_anatomically",
    "vectorized_roc_auc",
]


def configure_chinese_font() -> bool:
    """为无头 Matplotlib 自动配置跨平台中文字体（Linux / macOS / Windows 优雅回退）。"""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    plt.rcParams["axes.unicode_minus"] = False

    # 1. 优先尝试常见 Linux CJK 字体文件（含默认 Noto Sans CJK SC）
    added_path: str | None = None
    for candidate in _CJK_FONT_CANDIDATE_PATHS:
        if Path(candidate).is_file():
            try:
                font_manager.fontManager.addfont(candidate)
                added_path = candidate
                break
            except Exception:
                continue

    if added_path == FONT_PATH:
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
        return True

    # 2. 按优先级检索系统已安装的跨平台中文字体（macOS / Windows / Linux）
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for family in _CJK_FONT_CANDIDATE_FAMILIES:
        if family in installed:
            plt.rcParams["font.family"] = "sans-serif"
            plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
            return True

    if added_path is not None:
        family = font_manager.FontProperties(fname=added_path).get_name()
        plt.rcParams["font.family"] = "sans-serif"
        plt.rcParams["font.sans-serif"] = [family, "DejaVu Sans"]
        return True

    return False


def make_second_diff_matrix(n_times: int) -> np.ndarray:
    """构造二阶时间差分矩阵 D2，形状为 (max(L-2, 0), L)，每行为 [1, -2, 1]。"""
    if n_times < 3:
        return np.zeros((0, n_times), dtype=np.float64)
    d2 = np.zeros((n_times - 2, n_times), dtype=np.float64)
    idx = np.arange(n_times - 2)
    d2[idx, idx] = 1.0
    d2[idx, idx + 1] = -2.0
    d2[idx, idx + 2] = 1.0
    return d2


def encode_binary_targets(
    y: np.ndarray,
    classes: np.ndarray | None = None,
    balanced: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """将二分类标签编码为零均值数值目标向量。

    当 ``balanced=True`` 时，正类编码为 ``+N / (2 N_+)``，负类编码为 ``-N / (2 N_-)``：
    - 类别均衡时严格退化为 ``{-1, +1}``；
    - 类别不均衡时提供逆频率加权，同时严格保持目标均值恒为 0，
      使闭式岭回归投影矩阵 ``P_tr`` 完全独立于标签向量 ``y``。
    """
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"标签 y 必须为一维数组，当前形状为 {y_arr.shape}。")
    if classes is None:
        classes_arr = np.unique(y_arr)
    else:
        classes_arr = np.asarray(classes)
    if len(classes_arr) != 2:
        raise ValueError(f"仅支持二分类任务，当前检测到 {len(classes_arr)} 个类别：{classes_arr}。")

    is_pos = y_arr == classes_arr[1]
    is_neg = y_arr == classes_arr[0]
    n_pos = int(np.sum(is_pos))
    n_neg = int(np.sum(is_neg))
    if n_pos == 0 or n_neg == 0 or (n_pos + n_neg) != len(y_arr):
        raise ValueError("训练或测试折中必须同时包含两个目标类别，且不能存在未知标签。")

    n = float(len(y_arr))
    if balanced:
        pos_val = n / (2.0 * n_pos)
        neg_val = -n / (2.0 * n_neg)
        targets = np.where(is_pos, pos_val, neg_val).astype(np.float64)
    else:
        targets = np.where(is_pos, 1.0, -1.0).astype(np.float64)
        targets = targets - targets.mean()
    return targets, classes_arr


def vectorized_roc_auc(scores: np.ndarray, y_bin: np.ndarray) -> np.ndarray:
    """沿最后一维向量化计算精确 ROC-AUC，与 sklearn.metrics.roc_auc_score 数值一致。

    Parameters
    ----------
    scores : ndarray, shape (..., n_samples)
        决策函数得分，沿最后一维排序。
    y_bin : ndarray, shape (n_samples,) or broadcastable to scores.shape
        二值真实标签（0/1 或 bool）。
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    y_arr = np.asarray(y_bin, dtype=np.float64)
    if y_arr.ndim == 1:
        y_bcast = np.broadcast_to(y_arr, scores_arr.shape)
    else:
        y_bcast = np.broadcast_to(y_arr, scores_arr.shape)

    n_samples = scores_arr.shape[-1]
    order = np.argsort(scores_arr, axis=-1, kind="quicksort")
    sorted_scores = np.take_along_axis(scores_arr, order, axis=-1)
    has_ties = bool(np.any(sorted_scores[..., 1:] == sorted_scores[..., :-1]))

    n_pos = y_bcast.sum(axis=-1)
    n_neg = float(n_samples) - n_pos
    denom = n_pos * n_neg
    if np.any(denom <= 0):
        raise ValueError("计算 ROC-AUC 时测试样本必须同时包含正负两类。")
    offset = 0.5 * n_pos * (n_pos + 1.0)

    if not has_ties:
        y_ordered = np.take_along_axis(y_bcast, order, axis=-1)
        rank_vals = np.arange(1.0, n_samples + 1.0, dtype=np.float64)
        pos_rank_sum = np.sum(y_ordered * rank_vals, axis=-1)
        return (pos_rank_sum - offset) / denom

    # 存在并列得分时，仅对出现并列的行使用精确平均秩（与 sklearn 完全等价）
    flat_scores = scores_arr.reshape(-1, n_samples)
    flat_y = y_bcast.reshape(-1, n_samples)
    flat_sorted = sorted_scores.reshape(-1, n_samples)
    flat_order = order.reshape(-1, n_samples)
    tie_mask = np.any(flat_sorted[:, 1:] == flat_sorted[:, :-1], axis=-1)

    rank_vals = np.arange(1.0, n_samples + 1.0, dtype=np.float64)
    pos_rank_sum = np.empty(flat_scores.shape[0], dtype=np.float64)
    if np.any(~tie_mask):
        y_ord_no_tie = np.take_along_axis(flat_y[~tie_mask], flat_order[~tie_mask], axis=-1)
        pos_rank_sum[~tie_mask] = np.sum(y_ord_no_tie * rank_vals, axis=-1)
    for idx in np.flatnonzero(tie_mask):
        ranks = rankdata(flat_scores[idx], method="average")
        pos_rank_sum[idx] = float(np.dot(ranks, flat_y[idx]))
    pos_rank_sum = pos_rank_sum.reshape(scores_arr.shape[:-1])
    return (pos_rank_sum - offset) / denom


class WithinSensorScaler(TransformerMixin, BaseEstimator):
    """防数据泄露的电极内全窗标准化器。

    仅在当前折训练集上估计每个电极（及对应滞后窗）的全试次×全时间点标量均值与标量标准差，
    在消除电极间直流偏置与整体幅值差异的同时，完整保留波形内部的时间形态与跨时间点相对振幅。
    不会原地修改输入数组。
    """

    def __init__(self, eps: float = 1e-12):
        self.eps = eps

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "WithinSensorScaler":
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim == 2:
            mean = float(np.mean(X_arr))
            std = float(np.std(X_arr))
            self.mean_ = np.asarray(mean, dtype=np.float64)
            self.scale_ = np.asarray(std if std > self.eps else 1.0, dtype=np.float64)
        elif X_arr.ndim == 3:
            mean = np.mean(X_arr, axis=(0, 2), keepdims=True)
            std = np.std(X_arr, axis=(0, 2), keepdims=True)
            self.mean_ = mean.astype(np.float64, copy=True)
            self.scale_ = np.where(std > self.eps, std, 1.0).astype(np.float64, copy=True)
        else:
            raise ValueError(f"WithinSensorScaler 仅支持 2D 或 3D 输入，当前维度：{X_arr.ndim}。")
        self.n_features_in_ = X_arr.shape[-1]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        out = (X_arr - self.mean_) / self.scale_
        return np.array(out, dtype=np.float64, copy=True)


class TemporalSmoothRidge(ClassifierMixin, BaseEstimator):
    """时间二阶差分平滑岭解码器（Temporal-Tikhonov Ridge）。

    优化目标：
        min_{w, b} (1 / N) || X w + b 1 - y ||_2^2 + lambda1 ||w||_2^2 + lambda2 ||D2 w||_2^2

    其中 D2 为二阶时间差分矩阵，用于约束相邻时间采样点权重曲率，抑制高频噪声过拟合。
    支持：
    - 折内闭式广义交叉验证（GCV）自动选择 ``(lambda1, lambda2)``；
    - 导出与标签无关的闭式投影矩阵 ``projection_matrix_`` (L, N_tr)，用于百倍加速精确置换；
    - 同步计算 Haufe (2014) 前向时间激活模式 ``haufe_pattern_``，并兼容 ``mne.decoding.LinearModel``。
    """

    def __init__(
        self,
        lambda1: float | None = None,
        lambda2: float | None = None,
        lambda1_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
        lambda2_grid: tuple[float, ...] = (0.0, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
        class_weight: str | None = "balanced",
    ):
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.lambda1_grid = lambda1_grid
        self.lambda2_grid = lambda2_grid
        self.class_weight = class_weight

    def _solve_system(
        self,
        gram: np.ndarray,
        n_samples: int,
        p2: np.ndarray,
        l1: float,
        l2: float,
    ) -> tuple[np.ndarray, bool]:
        n_features = gram.shape[0]
        reg = (n_samples * float(l1)) * np.eye(n_features, dtype=np.float64)
        if l2 > 0.0 and p2.size > 0:
            reg = reg + (n_samples * float(l2)) * p2
        system = gram + reg
        # 若 l1==0 可能导致奇异，加入极小抖动保障 Cholesky 数值稳定性
        jitter = 0.0
        for _ in range(6):
            try:
                if jitter > 0.0:
                    return linalg.cho_factor(
                        system + jitter * np.eye(n_features, dtype=np.float64),
                        lower=True,
                        check_finite=False,
                    )
                return linalg.cho_factor(system, lower=True, check_finite=False)
            except linalg.LinAlgError:
                jitter = 1e-12 if jitter == 0.0 else jitter * 100.0
        raise linalg.LinAlgError("TemporalSmoothRidge 正规方程非正定，无法完成 Cholesky 分解。")

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TemporalSmoothRidge":
        X_arr = np.array(X, dtype=np.float64, copy=True)
        if X_arr.ndim != 2:
            raise ValueError(f"输入 X 必须为二维数组 (n_trials, n_times)，当前形状：{X_arr.shape}。")
        n_samples, n_features = X_arr.shape
        y_t, classes = encode_binary_targets(
            y, balanced=(self.class_weight == "balanced")
        )

        x_mean = X_arr.mean(axis=0)
        X_c = X_arr - x_mean
        gram = X_c.T @ X_c
        rhs = X_c.T @ y_t
        d2 = make_second_diff_matrix(n_features)
        p2 = d2.T @ d2

        l1_candidates = (float(self.lambda1),) if self.lambda1 is not None else tuple(
            float(v) for v in self.lambda1_grid
        )
        l2_candidates = (float(self.lambda2),) if self.lambda2 is not None else tuple(
            float(v) for v in self.lambda2_grid
        )

        best_gcv = np.inf
        best_pair = (l1_candidates[0], l2_candidates[0])
        # 小矩阵 (L ~ 52) 的 Cholesky/线性求解使用单线程 BLAS，避免 40 核线程唤醒抖动
        with threadpool_limits(limits=1):
            if len(l1_candidates) * len(l2_candidates) > 1:
                for l1 in l1_candidates:
                    for l2 in l2_candidates:
                        cho = self._solve_system(gram, n_samples, p2, l1, l2)
                        w_cand = linalg.cho_solve(cho, rhs, check_finite=False)
                        # 有效自由度 df = tr(H) = tr(A^{-1} X_c^T X_c)
                        a_inv_gram = linalg.cho_solve(cho, gram, check_finite=False)
                        df = float(np.trace(a_inv_gram))
                        denom = max(1.0 - df / float(n_samples), 1e-6)
                        resid = y_t - X_c @ w_cand
                        gcv = (float(np.dot(resid, resid)) / float(n_samples)) / (
                            denom * denom
                        )
                        if gcv < best_gcv:
                            best_gcv = gcv
                            best_pair = (l1, l2)

            best_l1, best_l2 = best_pair
            cho = self._solve_system(gram, n_samples, p2, best_l1, best_l2)
            # 闭式投影矩阵 P_tr = A^{-1} X_c^T，完全不依赖标签 y
            proj_matrix = linalg.cho_solve(cho, X_c.T, check_finite=False)
            w = proj_matrix @ y_t
            if not np.isfinite(best_gcv):
                a_inv_gram = linalg.cho_solve(cho, gram, check_finite=False)
                df = float(np.trace(a_inv_gram))
                denom = max(1.0 - df / float(n_samples), 1e-6)
                resid = y_t - X_c @ w
                best_gcv = (float(np.dot(resid, resid)) / float(n_samples)) / (
                    denom * denom
                )

        cov_x = gram / float(max(n_samples - 1, 1))
        haufe_pattern = cov_x @ w

        self.classes_ = classes
        self.n_features_in_ = n_features
        self.lambda1_ = best_l1
        self.lambda2_ = best_l2
        self.gcv_score_ = float(best_gcv)
        self.x_mean_ = x_mean
        self.projection_matrix_ = proj_matrix
        self.coef_ = w.reshape(1, -1)
        self.intercept_ = np.array([-float(np.dot(x_mean, w))], dtype=np.float64)
        self.haufe_pattern_ = haufe_pattern
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.coef_[0] + self.intercept_[0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return self.classes_[(scores >= 0.0).astype(int)]

    def fit_permuted_weights(self, Y_perm_encoded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """利用预计算投影矩阵 P_tr 并行求解 B 组置换标签对应的权重与截距。"""
        W_perm = self.projection_matrix_ @ Y_perm_encoded  # (L, B)
        b_perm = -(self.x_mean_ @ W_perm)  # (B,)
        return W_perm, b_perm


def build_lag_grid(
    sfreq: float,
    max_lag_ms: float = 60.0,
    lag_step_ms: float | None = None,
    lag_samples: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """构造对称的整数采样点滞后网格，严格包含 0 滞后点。"""
    if lag_samples is not None:
        shifts = np.asarray(lag_samples, dtype=int)
    else:
        if lag_step_ms is None:
            # 256 Hz 时 1 采样点约 3.91 ms；更高采样率时默认约 4 ms 步长
            sample_ms = 1000.0 / float(sfreq)
            step = 1 if sample_ms >= 3.0 else max(1, int(round(4.0 / sample_ms)))
        else:
            step = max(1, int(round(float(lag_step_ms) * float(sfreq) / 1000.0)))
        max_shift_raw = int(round(float(max_lag_ms) * float(sfreq) / 1000.0))
        n_steps = max(1, max_shift_raw // step)
        shifts = np.arange(-n_steps * step, n_steps * step + 1, step, dtype=int)

    if shifts.ndim != 1 or len(shifts) == 0:
        raise ValueError("lag_samples 必须为非空一维整数数组。")
    zero_matches = np.flatnonzero(shifts == 0)
    if len(zero_matches) != 1:
        raise ValueError(f"滞后网格必须严格包含一个 0 滞后点，当前 shifts={shifts}。")
    lag_times_ms = shifts.astype(np.float64) / float(sfreq) * 1000.0
    return shifts, lag_times_ms, int(zero_matches[0])


def compute_lag_gal(
    X: np.ndarray | mne.BaseEpochs,
    y: np.ndarray,
    sfreq: float | None = None,
    tmin: float | None = None,
    window: tuple[float, float] = (0.05, 0.25),
    max_lag_ms: float = 60.0,
    lag_step_ms: float | None = None,
    lag_samples: np.ndarray | None = None,
    cv=None,
    lambda1: float | None = None,
    lambda2: float | None = None,
    lambda1_grid: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0),
    lambda2_grid: tuple[float, ...] = (0.0, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    scaling: str = "within_sensor",
    class_weight: str | None = "balanced",
    random_state: int = 42,
    return_fold_artifacts: bool = True,
) -> dict:
    """计算严格防数据泄露的三维滞后跨位置泛化张量 G(i, j, Δτ)。

    Parameters
    ----------
    X : ndarray (n_trials, n_channels, n_times_full) or mne.BaseEpochs
        完整时间窗 EEG 或 CSD 数组（单位 ``V`` 或 ``V/m²``），须覆盖
        ``[window[0] - max_lag, window[1] + max_lag]`` 保护边界。绝不原地修改输入。
    y : ndarray, shape (n_trials,)
        二分类试次标签。
    sfreq : float | None
        采样率（Hz）；若 ``X`` 为 ``mne.BaseEpochs`` 可自动读取。
    tmin : float | None
        Epoch 起始时间（s）；若 ``X`` 为 ``mne.BaseEpochs`` 可自动读取。
    window : tuple[float, float]
        源电极锚定特征窗 ``(t0, t1)``（单位 ``s``），默认 ``(0.05, 0.25)``。
    max_lag_ms : float
        最大双向滞后幅度（单位 ``ms``），默认 ``60.0``。
    scaling : {"within_sensor", "standard_source"}
        ``"within_sensor"`` 为防偏移电极内全局标准化（默认）；
        ``"standard_source"`` 模拟原版逐点源电极标准化，用于消融对照。
    """
    if isinstance(X, mne.BaseEpochs):
        data = X.get_data(copy=True)
        sfreq_val = float(X.info["sfreq"]) if sfreq is None else float(sfreq)
        tmin_val = float(X.tmin) if tmin is None else float(tmin)
        ch_names = list(X.ch_names)
    else:
        data = np.array(X, dtype=np.float64, copy=True)
        if sfreq is None or tmin is None:
            raise ValueError("当输入为 ndarray 时，必须显式提供 sfreq 与 tmin。")
        sfreq_val = float(sfreq)
        tmin_val = float(tmin)
        ch_names = [f"CH{i:02d}" for i in range(data.shape[1])]

    if data.ndim != 3:
        raise ValueError(f"X 必须为三维张量 (n_trials, n_channels, n_times)，当前形状：{data.shape}。")

    y_arr = np.array(y, copy=True)
    n_trials, n_channels, n_times_full = data.shape
    if len(y_arr) != n_trials:
        raise ValueError(f"X 试次数 ({n_trials}) 与 y 长度 ({len(y_arr)}) 不一致。")

    classes = np.unique(y_arr)
    if len(classes) != 2:
        raise ValueError(f"仅支持二分类任务，当前类别数：{len(classes)}。")

    times_full = tmin_val + np.arange(n_times_full, dtype=np.float64) / sfreq_val
    t0, t1 = float(window[0]), float(window[1])
    if t1 <= t0:
        raise ValueError(f"无效特征窗：{window}。")

    start_idx = int(np.argmin(np.abs(times_full - t0)))
    end_idx = int(np.argmin(np.abs(times_full - t1))) + 1
    win_len = end_idx - start_idx
    if win_len < 3:
        raise ValueError(f"特征窗采样点数过少 ({win_len})，至少需要 3 个采样点。")

    shifts, lag_times_ms, zero_lag_idx = build_lag_grid(
        sfreq_val,
        max_lag_ms=max_lag_ms,
        lag_step_ms=lag_step_ms,
        lag_samples=lag_samples,
    )
    n_lags = len(shifts)

    if start_idx + int(shifts.min()) < 0 or end_idx + int(shifts.max()) > n_times_full:
        raise ValueError(
            "Epoch 时间边界不足以覆盖滞后保护区："
            f"核心窗索引 [{start_idx}, {end_idx}), 滞后偏移 [{shifts.min()}, {shifts.max()}], "
            f"总长度 {n_times_full}。"
        )

    if cv is None:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
        fold_splits = list(splitter.split(np.zeros(n_trials), y_arr))
    elif hasattr(cv, "split"):
        fold_splits = list(cv.split(np.zeros(n_trials), y_arr))
    else:
        fold_splits = [(np.asarray(tr, dtype=int), np.asarray(te, dtype=int)) for tr, te in cv]

    n_folds = len(fold_splits)
    fold_lag_gal = np.empty((n_folds, n_channels, n_channels, n_lags), dtype=np.float64)
    fold_haufe = np.empty((n_folds, n_channels, win_len), dtype=np.float64)
    fold_weights = np.empty((n_folds, n_channels, win_len), dtype=np.float64)
    selected_l1 = np.empty((n_folds, n_channels), dtype=np.float64)
    selected_l2 = np.empty((n_folds, n_channels), dtype=np.float64)
    fold_artifacts: list[dict] = []

    d2 = make_second_diff_matrix(win_len)

    for k, (train_idx, test_idx) in enumerate(fold_splits):
        train_idx = np.asarray(train_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        y_tr = y_arr[train_idx]
        y_te = y_arr[test_idx]
        y_te_bin = (y_te == classes[1]).astype(np.float64)
        n_tr = len(train_idx)
        n_te = len(test_idx)

        # 按当前折训练集独立做标准化，严格杜绝测试折统计量泄露
        X_tr_zero = np.empty((n_channels, n_tr, win_len), dtype=np.float64)
        X_te_all = np.empty((n_channels, n_lags, n_te, win_len), dtype=np.float64)
        scaler_means = np.empty((n_channels, n_lags), dtype=np.float64)
        scaler_scales = np.empty((n_channels, n_lags), dtype=np.float64)

        if scaling == "within_sensor":
            for l_idx, shift in enumerate(shifts):
                s0 = start_idx + int(shift)
                s1 = end_idx + int(shift)
                tr_block = data[train_idx, :, s0:s1]  # (N_tr, C, L)
                te_block = data[test_idx, :, s0:s1]  # (N_te, C, L)
                scaler = WithinSensorScaler().fit(tr_block)
                scaler_means[:, l_idx] = scaler.mean_.ravel()
                scaler_scales[:, l_idx] = scaler.scale_.ravel()
                te_scaled = scaler.transform(te_block)
                X_te_all[:, l_idx, :, :] = np.transpose(te_scaled, (1, 0, 2))
                if l_idx == zero_lag_idx:
                    tr_scaled = scaler.transform(tr_block)
                    X_tr_zero[:, :, :] = np.transpose(tr_scaled, (1, 0, 2))
        elif scaling == "standard_source":
            # 仅用于消融对比：逐时间点按训练折标准化
            tr_zero_raw = data[train_idx, :, start_idx:end_idx]  # (N_tr, C, L)
            mu_pt = tr_zero_raw.mean(axis=0)  # (C, L)
            sd_pt = tr_zero_raw.std(axis=0)
            sd_pt = np.where(sd_pt > 1e-12, sd_pt, 1.0)
            for c in range(n_channels):
                X_tr_zero[c] = (tr_zero_raw[:, c, :] - mu_pt[c]) / sd_pt[c]
            for l_idx, shift in enumerate(shifts):
                s0 = start_idx + int(shift)
                s1 = end_idx + int(shift)
                te_raw = data[test_idx, :, s0:s1]
                for c in range(n_channels):
                    X_te_all[c, l_idx] = (te_raw[:, c, :] - mu_pt[c]) / sd_pt[c]
            scaler_means.fill(np.nan)
            scaler_scales.fill(np.nan)
        else:
            raise ValueError(f"未知 scaling 参数：{scaling}。")

        P_tr_fold = np.empty((n_channels, win_len, n_tr), dtype=np.float64)
        x_mean_fold = np.empty((n_channels, win_len), dtype=np.float64)
        X_te_flat = X_te_all.reshape(n_channels * n_lags * n_te, win_len)

        for i in range(n_channels):
            est = TemporalSmoothRidge(
                lambda1=lambda1,
                lambda2=lambda2,
                lambda1_grid=lambda1_grid,
                lambda2_grid=lambda2_grid,
                class_weight=class_weight,
            )
            est.fit(X_tr_zero[i], y_tr)
            w_i = est.coef_[0]
            b_i = est.intercept_[0]
            fold_weights[k, i] = w_i
            fold_haufe[k, i] = est.haufe_pattern_
            selected_l1[k, i] = est.lambda1_
            selected_l2[k, i] = est.lambda2_
            P_tr_fold[i] = est.projection_matrix_
            x_mean_fold[i] = est.x_mean_

            scores_i = (X_te_flat @ w_i + b_i).reshape(n_channels, n_lags, n_te)
            fold_lag_gal[k, i] = vectorized_roc_auc(scores_i, y_te_bin)

        if return_fold_artifacts:
            fold_artifacts.append(
                {
                    "fold": k,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                    "P_tr": P_tr_fold,
                    "x_mean": x_mean_fold,
                    "X_te_scaled": X_te_all,
                    "scaler_means": scaler_means,
                    "scaler_scales": scaler_scales,
                    "lambda1_selected": selected_l1[k].copy(),
                    "lambda2_selected": selected_l2[k].copy(),
                    "classes": classes.copy(),
                    "class_weight": class_weight,
                }
            )

    mean_lag_gal = fold_lag_gal.mean(axis=0)
    mean_haufe = fold_haufe.mean(axis=0)
    haufe_norms = np.linalg.norm(mean_haufe, axis=1, keepdims=True) + 1e-12
    haufe_norm = np.abs(mean_haufe) / haufe_norms
    mean_weights = fold_weights.mean(axis=0)

    # 权重二阶差分粗糙度：衡量时间平滑效果（越小越平滑）
    w_norms = np.linalg.norm(mean_weights, axis=1) + 1e-12
    w_curv = np.linalg.norm(mean_weights @ d2.T, axis=1) if d2.size > 0 else np.zeros(n_channels)
    weight_roughness = w_curv / w_norms

    result = {
        "lag_gal": mean_lag_gal,
        "fold_lag_gal": fold_lag_gal,
        "lag_samples": shifts,
        "lag_times_ms": lag_times_ms,
        "zero_lag_idx": zero_lag_idx,
        "window_times_s": times_full[start_idx:end_idx].copy(),
        "window_start_idx": start_idx,
        "window_end_idx": end_idx,
        "sfreq": sfreq_val,
        "tmin": tmin_val,
        "ch_names": ch_names,
        "classes": classes,
        "haufe_patterns": mean_haufe,
        "haufe_patterns_norm": haufe_norm,
        "fold_haufe_patterns": fold_haufe,
        "weights": mean_weights,
        "fold_weights": fold_weights,
        "weight_roughness": weight_roughness,
        "selected_lambda1": selected_l1,
        "selected_lambda2": selected_l2,
        "scaling": scaling,
        "class_weight": class_weight,
    }
    if return_fold_artifacts:
        result["fold_artifacts"] = fold_artifacts
    return result


def generate_stratified_permutations(
    y: np.ndarray,
    fold_splits: list[tuple[np.ndarray, np.ndarray]],
    n_permutations: int,
    random_state: int = 42,
) -> np.ndarray:
    """在各不相交测试折内部独立置换标签，精确保持每折训练与测试集的类别比例。"""
    y_arr = np.asarray(y)
    n_trials = len(y_arr)
    rng = np.random.default_rng(random_state)
    y_perms = np.empty((n_permutations, n_trials), dtype=y_arr.dtype)

    # 检查测试折是否覆盖全部试次且两两不相交
    covered = np.zeros(n_trials, dtype=int)
    test_blocks = [np.asarray(te, dtype=int) for _, te in fold_splits]
    for te in test_blocks:
        covered[te] += 1
    is_exact_partition = bool(np.all(covered == 1))

    if is_exact_partition:
        for b in range(n_permutations):
            perm_y = y_arr.copy()
            for te in test_blocks:
                perm_y[te] = rng.permutation(y_arr[te])
            y_perms[b] = perm_y
    else:
        classes = np.unique(y_arr)
        for b in range(n_permutations):
            while True:
                cand = rng.permutation(y_arr)
                valid = True
                for tr, te in fold_splits:
                    if len(np.unique(cand[tr])) < len(classes) or len(np.unique(cand[te])) < len(classes):
                        valid = False
                        break
                if valid:
                    y_perms[b] = cand
                    break
    return y_perms


def _run_permutation_chunk(payload: dict) -> tuple[int, int, int, np.ndarray]:
    """闭式矩阵乘法精确置换工作函数（按折与源电极分块，供多进程无争抢并行）。"""
    fold_idx = payload["fold_idx"]
    i_start = payload["i_start"]
    i_end = payload["i_end"]
    P_tr_chunk = payload["P_tr_chunk"]  # (C_chunk, L, N_tr)
    x_mean_chunk = payload["x_mean_chunk"]  # (C_chunk, L)
    X_te_scaled = payload["X_te_scaled"]  # (C, n_lags, N_te, L)
    Y_encoded = payload["Y_encoded"]  # (N_tr, B)
    y_te_perms_bin = payload["y_te_perms_bin"]  # (B, N_te) float64

    n_src_chunk = P_tr_chunk.shape[0]
    n_channels, n_lags, n_te, win_len = X_te_scaled.shape
    n_perms = y_te_perms_bin.shape[0]

    n_pos = y_te_perms_bin.sum(axis=1)
    n_neg = float(n_te) - n_pos
    denom = n_pos * n_neg
    if np.any(denom <= 0):
        raise ValueError("置换测试折中出现了单类别退化情形。")
    offset = 0.5 * n_pos * (n_pos + 1.0)
    rank_vals = np.arange(1.0, n_te + 1.0, dtype=np.float64)

    # 在多进程 worker 内部固定 BLAS 单线程，避免多进程 OpenBLAS 线程争抢
    with threadpool_limits(limits=1):
        X_flat_T = np.ascontiguousarray(
            X_te_scaled.reshape(n_channels * n_lags * n_te, win_len).T
        )
        chunk_null_auc = np.empty(
            (n_perms, n_src_chunk, n_channels, n_lags), dtype=np.float64
        )
        batch_size = min(n_perms, 64)

        for local_i in range(n_src_chunk):
            # 一次矩阵乘法即可求得该源电极全部 B 组置换权重 W_perm = P_tr @ Y_encoded
            W_perm = P_tr_chunk[local_i] @ Y_encoded  # (L, B)
            b_perm = -(x_mean_chunk[local_i] @ W_perm)  # (B,)

            for b0 in range(0, n_perms, batch_size):
                b1 = min(b0 + batch_size, n_perms)
                scores = (W_perm[:, b0:b1].T @ X_flat_T).reshape(
                    b1 - b0, n_channels, n_lags, n_te
                )
                scores += b_perm[b0:b1, None, None, None]

                for local_b in range(b1 - b0):
                    b = b0 + local_b
                    sb = scores[local_b]  # (C, n_lags, N_te)
                    yb = y_te_perms_bin[b]  # (N_te,)
                    order = np.argsort(sb, axis=-1, kind="quicksort")
                    sorted_sb = np.take_along_axis(sb, order, axis=-1)
                    if np.any(sorted_sb[..., 1:] == sorted_sb[..., :-1]):
                        chunk_null_auc[b, local_i] = vectorized_roc_auc(sb, yb)
                    else:
                        pos_sum = np.sum(yb[order] * rank_vals, axis=-1)
                        chunk_null_auc[b, local_i] = (pos_sum - offset[b]) / denom[b]

    return fold_idx, i_start, i_end, chunk_null_auc


def fast_permutation_lag_gal(
    lag_gal_result: dict,
    y: np.ndarray,
    n_permutations: int = 500,
    random_state: int = 42,
    y_perms: np.ndarray | None = None,
    n_jobs: int | None = None,
    return_null_tensor: bool = False,
) -> dict:
    """基于闭式投影矩阵 P_tr 的并行精确标签置换引擎。

    利用每折缓存的 ``P_tr`` 与标准化的测试张量，无需重新拟合模型即可一次性求得全部 ``B`` 组
    置换权重 ``W_perm = P_tr @ Y_perm``，并输出：
    - 峰值效应 ``max_Δτ |G(i, j, Δτ) - 0.5|`` 的经验 p 值；
    - 零滞后剥离增益 ``Δ_lag`` 的经验 p 值；
    - 零滞后效应 ``|G(i, j, 0) - 0.5|`` 的经验 p 值；
    - 每个滞后点的 95% 置换零分布区间 ``[null_ci95_low, null_ci95_high]``。
    """
    if "fold_artifacts" not in lag_gal_result:
        raise ValueError("lag_gal_result 缺少 fold_artifacts，请在 compute_lag_gal 中设置 return_fold_artifacts=True。")

    t_start = time.perf_counter()
    fold_artifacts = lag_gal_result["fold_artifacts"]
    n_folds = len(fold_artifacts)
    classes = lag_gal_result["classes"]
    balanced = lag_gal_result.get("class_weight", "balanced") == "balanced"
    y_arr = np.asarray(y)

    fold_splits = [(fa["train_idx"], fa["test_idx"]) for fa in fold_artifacts]
    if y_perms is None:
        perms = generate_stratified_permutations(
            y_arr, fold_splits, n_permutations=n_permutations, random_state=random_state
        )
    else:
        perms = np.asarray(y_perms)
        if perms.ndim != 2 or perms.shape[1] != len(y_arr):
            raise ValueError(f"y_perms 形状应为 (B, {len(y_arr)})，当前为 {perms.shape}。")
        n_permutations = perms.shape[0]

    n_channels = fold_artifacts[0]["P_tr"].shape[0]
    n_lags = fold_artifacts[0]["X_te_scaled"].shape[1]
    cpu_cnt = max(1, os.cpu_count() or 1)
    if n_jobs is None or n_jobs < 0:
        max_workers = min(cpu_cnt, max(n_folds, min(15, n_folds * 3)))
    else:
        max_workers = min(cpu_cnt, max(1, int(n_jobs)))

    total_work = n_permutations * n_channels * n_lags
    use_mp = max_workers > 1 and total_work >= 50000
    n_src_chunks = (
        max(1, min(n_channels, max_workers // max(n_folds, 1))) if use_mp else 1
    )
    chunk_edges = np.linspace(0, n_channels, n_src_chunks + 1, dtype=int)

    payloads = []
    for k, fa in enumerate(fold_artifacts):
        tr_idx = fa["train_idx"]
        te_idx = fa["test_idx"]
        y_tr_perms = perms[:, tr_idx]
        Y_encoded = np.empty((len(tr_idx), n_permutations), dtype=np.float64)
        for b in range(n_permutations):
            Y_encoded[:, b], _ = encode_binary_targets(
                y_tr_perms[b], classes=classes, balanced=balanced
            )
        y_te_perms_bin = (perms[:, te_idx] == classes[1]).astype(np.float64)

        for c_idx in range(n_src_chunks):
            i0, i1 = int(chunk_edges[c_idx]), int(chunk_edges[c_idx + 1])
            if i0 >= i1:
                continue
            payloads.append(
                {
                    "fold_idx": k,
                    "i_start": i0,
                    "i_end": i1,
                    "P_tr_chunk": fa["P_tr"][i0:i1],
                    "x_mean_chunk": fa["x_mean"][i0:i1],
                    "X_te_scaled": fa["X_te_scaled"],
                    "Y_encoded": Y_encoded,
                    "y_te_perms_bin": y_te_perms_bin,
                }
            )

    null_lag_gal = np.zeros(
        (n_permutations, n_channels, n_channels, n_lags), dtype=np.float64
    )
    inv_folds = 1.0 / float(n_folds)
    if use_mp:
        with ProcessPoolExecutor(max_workers=min(max_workers, len(payloads))) as executor:
            for _, i0, i1, chunk_auc in executor.map(_run_permutation_chunk, payloads):
                null_lag_gal[:, i0:i1, :, :] += chunk_auc * inv_folds
    else:
        for p in payloads:
            _, i0, i1, chunk_auc = _run_permutation_chunk(p)
            null_lag_gal[:, i0:i1, :, :] += chunk_auc * inv_folds

    obs_lag_gal = lag_gal_result["lag_gal"]
    zero_idx = int(lag_gal_result["zero_lag_idx"])

    obs_abs_eff = np.abs(obs_lag_gal - 0.5)
    obs_peak_eff = np.max(obs_abs_eff, axis=-1)
    obs_zero_eff = obs_abs_eff[:, :, zero_idx]
    obs_lag_gain = obs_peak_eff - obs_zero_eff

    null_abs_eff = np.abs(null_lag_gal - 0.5)
    null_peak_eff = np.max(null_abs_eff, axis=-1)  # (B, C, C)
    null_zero_eff = null_abs_eff[:, :, :, zero_idx]  # (B, C, C)
    null_lag_gain = null_peak_eff - null_zero_eff  # (B, C, C)

    # Phipson & Smyth (2010) 逐边未池化经验 p 值（保留用于透明对照）
    eps_cmp = 1e-15
    p_peak_unpooled = (
        1.0 + np.sum(null_peak_eff >= (obs_peak_eff[None, :, :] - eps_cmp), axis=0)
    ) / float(n_permutations + 1)
    p_lag_unpooled = (
        1.0 + np.sum(null_lag_gain >= (obs_lag_gain[None, :, :] - eps_cmp), axis=0)
    ) / float(n_permutations + 1)
    p_zero_unpooled = (
        1.0 + np.sum(null_zero_eff >= (obs_zero_eff[None, :, :] - eps_cmp), axis=0)
    ) / float(n_permutations + 1)

    def _pooled_loo_studentized_p(
        obs_mat: np.ndarray, null_cube: np.ndarray, unpooled_mat: np.ndarray
    ) -> np.ndarray:
        """非对角电极对的留一学生化池化经验置换 p 值。

        在 M = C(C-1) 较高而置换次数 B 有限（如 200–500）时，逐边计数 p 值存在 1/(B+1)
        分辨率下界，会使稀疏真信号无法通过 BH-FDR；通过按各电极对自身零分布做留一学生化
        再跨非对角池化，可将尾部经验分辨率提升 M 倍，同时严格保持零假设下均匀校准。
        """
        n_b, n_ch, _ = null_cube.shape
        off = ~np.eye(n_ch, dtype=bool)
        n_off = int(np.sum(off))
        if n_b < 4 or n_off < 2:
            return unpooled_mat.copy()

        x_null = null_cube[:, off]  # (B, M)
        x_obs = obs_mat[off]  # (M,)
        s1 = np.sum(x_null, axis=0)
        s2 = np.sum(x_null * x_null, axis=0)
        mu = s1 / float(n_b)
        var = np.maximum((s2 - float(n_b) * mu * mu) / float(n_b - 1), 1e-18)
        sd = np.sqrt(var)
        z_obs = (x_obs - mu) / sd

        mu_loo = (s1[None, :] - x_null) / float(n_b - 1)
        var_loo = np.maximum(
            (s2[None, :] - x_null * x_null - float(n_b - 1) * mu_loo * mu_loo)
            / float(n_b - 2),
            1e-18,
        )
        z_null_sorted = np.sort(((x_null - mu_loo) / np.sqrt(var_loo)).ravel())
        idx = np.searchsorted(z_null_sorted, z_obs - 1e-12, side="left")
        ge_count = float(len(z_null_sorted)) - idx.astype(np.float64)
        p_off = (1.0 + ge_count) / float(len(z_null_sorted) + 1)

        p_out = unpooled_mat.copy()
        p_out[off] = p_off
        return p_out

    p_peak = _pooled_loo_studentized_p(obs_peak_eff, null_peak_eff, p_peak_unpooled)
    p_lag = _pooled_loo_studentized_p(obs_lag_gain, null_lag_gain, p_lag_unpooled)
    p_zero = _pooled_loo_studentized_p(obs_zero_eff, null_zero_eff, p_zero_unpooled)

    null_ci95_low = np.quantile(null_lag_gal, 0.025, axis=0)
    null_ci95_high = np.quantile(null_lag_gal, 0.975, axis=0)
    elapsed_s = time.perf_counter() - t_start

    out = {
        "p_peak": p_peak,
        "p_lag": p_lag,
        "p_zero": p_zero,
        "p_peak_unpooled": p_peak_unpooled,
        "p_lag_unpooled": p_lag_unpooled,
        "p_zero_unpooled": p_zero_unpooled,
        "null_ci95_low": null_ci95_low,
        "null_ci95_high": null_ci95_high,
        "null_peak_mean": null_peak_eff.mean(axis=0),
        "null_zero_mean": null_zero_eff.mean(axis=0),
        "null_lag_gain_mean": null_lag_gain.mean(axis=0),
        "n_permutations": int(n_permutations),
        "elapsed_s": float(elapsed_s),
    }
    if return_null_tensor:
        out["null_lag_gal"] = null_lag_gal
    return out


def decompose_lag_metrics(
    lag_gal: np.ndarray,
    lag_times_ms: np.ndarray,
    lag_samples: np.ndarray | None = None,
    p_peak: np.ndarray | None = None,
    p_lag: np.ndarray | None = None,
    p_zero: np.ndarray | None = None,
    delta0_ms: float = 8.0,
    alpha: float = 0.05,
    fdr_method: str = "indep",
    null_peak_mean: np.ndarray | None = None,
    null_zero_mean: np.ndarray | None = None,
    null_lag_gain_mean: np.ndarray | None = None,
    bidir_tol_ms: float = 20.0,
    require_bidirectional: bool = False,
) -> dict:
    """分解容积传导与延迟传播指标，并施加 MNE 原生 FDR、去偏与双向一致性门控。

    对每对非对角电极 (i != j) 计算：
    - 最优迁移滞后 ``tau_star_ms`` (τ*)；
    - 零滞后剥离增益 ``lag_gain`` (Δ_lag = |G(i, j, τ*) - 0.5| - |G(i, j, 0) - 0.5|)；
    - 方向性滞后不对称指数 ``dla`` (DLA)；
    - 去偏极值效应量 ``debiased_abs_eff_peak``（扣除置换零分布均值，消除多滞后极值上偏）；
    - 正/反极性拆解掩码 ``mask_directed_positive`` / ``mask_directed_negative``；
    - 严格双向一致性掩码 ``mask_directed_bidir``（要求反向也显著、滞后异号、DLA 异号且
      ``|τ*_{ij} + τ*_{ji}| <= bidir_tol_ms``）；
    - 极性反转误判纠正掩码 ``mask_polarity_corrected`` 与 ``mne.stats.fdr_correction`` 门控。
    """
    G = np.asarray(lag_gal, dtype=np.float64)
    lags_ms = np.asarray(lag_times_ms, dtype=np.float64)
    if G.ndim != 3 or G.shape[0] != G.shape[1] or G.shape[2] != len(lags_ms):
        raise ValueError(f"lag_gal 形状 {G.shape} 与 lag_times_ms 长度 {len(lags_ms)} 不匹配。")

    n_channels = G.shape[0]
    zero_candidates = np.flatnonzero(np.isclose(lags_ms, 0.0, atol=1e-9))
    if len(zero_candidates) != 1:
        raise ValueError(f"lag_times_ms 必须包含唯一 0 ms 点，当前为 {lags_ms}。")
    zero_idx = int(zero_candidates[0])

    if lag_samples is None:
        if len(lags_ms) > 1:
            step = float(np.median(np.diff(lags_ms)))
            shifts = np.round(lags_ms / step).astype(int)
        else:
            shifts = np.zeros(1, dtype=int)
    else:
        shifts = np.asarray(lag_samples, dtype=int)

    eff = G - 0.5
    abs_eff = np.abs(eff)
    eff_pos_peak = np.max(eff, axis=-1)
    eff_neg_peak = np.min(eff, axis=-1)

    # 精确并列时优先选择更接近 0 ms 的滞后，防止退化情形误选边界滞后
    max_abs_lag = float(np.max(np.abs(lags_ms))) + 1.0
    tie_broken = abs_eff - 1e-12 * (np.abs(lags_ms)[None, None, :] / max_abs_lag)
    best_lag_idx = np.argmax(tie_broken, axis=-1)

    ii, jj = np.meshgrid(np.arange(n_channels), np.arange(n_channels), indexing="ij")
    auc_zero = G[:, :, zero_idx].copy()
    eff_zero = eff[:, :, zero_idx].copy()
    abs_eff_zero = abs_eff[:, :, zero_idx].copy()

    auc_peak = G[ii, jj, best_lag_idx].copy()
    eff_peak = eff[ii, jj, best_lag_idx].copy()
    abs_eff_peak = abs_eff[ii, jj, best_lag_idx].copy()
    tau_star_ms = lags_ms[best_lag_idx].copy()
    tau_star_samples = shifts[best_lag_idx].copy()
    lag_gain = np.maximum(abs_eff_peak - abs_eff_zero, 0.0)

    # 去偏极值效应量：扣除置换零分布均值，使零滞后与多滞后模型在同一零均值标尺上可比
    debiased_abs_eff_peak = (
        abs_eff_peak - np.asarray(null_peak_mean, dtype=np.float64)
        if null_peak_mean is not None
        else None
    )
    debiased_abs_eff_zero = (
        abs_eff_zero - np.asarray(null_zero_mean, dtype=np.float64)
        if null_zero_mean is not None
        else None
    )
    debiased_lag_gain = (
        lag_gain - np.asarray(null_lag_gain_mean, dtype=np.float64)
        if null_lag_gain_mean is not None
        else None
    )
    debiased_eff_peak_signed = (
        np.sign(eff_peak) * np.maximum(debiased_abs_eff_peak, 0.0)
        if debiased_abs_eff_peak is not None
        else None
    )

    # 方向性滞后不对称指数 DLA：比较 Δτ > δ0 与对称负滞后 -Δτ 的平均绝对效应差
    pos_indices = []
    neg_indices = []
    for pos_i, lag_val in enumerate(lags_ms):
        if lag_val > delta0_ms + 1e-9:
            mirror = np.flatnonzero(np.isclose(lags_ms, -lag_val, atol=1e-6))
            if len(mirror) == 1:
                pos_indices.append(pos_i)
                neg_indices.append(int(mirror[0]))
    if pos_indices:
        dla = np.mean(abs_eff[:, :, pos_indices] - abs_eff[:, :, neg_indices], axis=-1)
    else:
        dla = np.zeros((n_channels, n_channels), dtype=np.float64)

    off_diag = ~np.eye(n_channels, dtype=bool)

    def _fdr_over_mask(
        p_mat: np.ndarray | None, domain_mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        mask = np.zeros((n_channels, n_channels), dtype=bool)
        q_mat = np.full((n_channels, n_channels), np.nan, dtype=np.float64)
        if p_mat is None:
            mask[domain_mask] = True
            return mask, q_mat
        if not np.any(domain_mask):
            return mask, q_mat
        p_arr = np.asarray(p_mat, dtype=np.float64)
        rej, q_vals = mne.stats.fdr_correction(
            p_arr[domain_mask], alpha=alpha, method=fdr_method
        )
        mask[domain_mask] = rej
        q_mat[domain_mask] = q_vals
        return mask, q_mat

    # 第一阶段：在全部 C(C-1) 对非对角电极上做峰值与零滞后效应 FDR 门控
    mask_peak, q_peak = _fdr_over_mask(p_peak, off_diag)
    mask_zero, q_zero = _fdr_over_mask(p_zero, off_diag)
    # 第二阶段：仅在已通过峰值 FDR 的显著耦合边上检验滞后剥离增益 Δ_lag，避免数百条纯噪声边稀释检验力
    mask_lag, q_lag = _fdr_over_mask(p_lag, mask_peak)

    # 三类物理机制分类（先算单向，再算严格双向一致性门控）
    mask_directed_unidir = (
        mask_peak & mask_lag & (tau_star_ms > delta0_ms) & (dla > 0.0) & off_diag
    )
    mask_directed_backward_unidir = (
        mask_peak & mask_lag & (tau_star_ms < -delta0_ms) & (dla < 0.0) & off_diag
    )
    # 双向一致性门控：正向通过 FDR (mask_peak & mask_lag) 且 τ* > δ0、DLA > 0，
    # 同时反向必须满足严格异号滞后 (rev_τ* < -δ0)、相反方向不对称 (rev_DLA < 0) 及
    # 量级吻合 (|τ*_{ij} + τ*_{ji}| <= bidir_tol_ms)。
    # 不强制反向也独立通过 870 对 FDR，避免因源/目标电极信噪比不对称误杀真实有向流；
    # 同时额外导出更严苛的互为 FDR 交集 mask_directed_mutual_fdr 供透明对照。
    rev_mask_peak = mask_peak.T
    rev_tau_ms = tau_star_ms.T
    rev_dla = dla.T
    bidir_mismatch_mat = np.abs(tau_star_ms + rev_tau_ms)
    mask_directed_bidir = (
        mask_directed_unidir
        & (rev_tau_ms < -delta0_ms)
        & (rev_dla < 0.0)
        & (bidir_mismatch_mat <= float(bidir_tol_ms) + 1e-9)
    )
    mask_directed_mutual_fdr = mask_directed_bidir & rev_mask_peak

    if require_bidirectional:
        mask_directed_forward = mask_directed_bidir.copy()
        mask_directed_backward = mask_directed_bidir.T.copy()
    else:
        mask_directed_forward = mask_directed_unidir.copy()
        mask_directed_backward = mask_directed_backward_unidir.copy()

    mask_directed_positive = mask_directed_forward & (eff_peak > 0.0)
    mask_directed_negative = mask_directed_forward & (eff_peak < 0.0)
    mask_directed_bidir_positive = mask_directed_bidir & (eff_peak > 0.0)
    mask_directed_bidir_negative = mask_directed_bidir & (eff_peak < 0.0)

    mask_zero_lag_shared = (
        mask_peak
        & (~mask_directed_forward)
        & (~mask_directed_backward)
        & (np.abs(tau_star_ms) <= delta0_ms + 1e-9)
        & off_diag
    )
    mask_broad_shared = (
        mask_peak
        & (~mask_directed_forward)
        & (~mask_directed_backward)
        & (np.abs(tau_star_ms) > delta0_ms + 1e-9)
        & off_diag
    )

    # 极性反转误判纠正：零滞后呈负效应、滞后对齐后反转为正效应且存在增益
    mask_polarity_corrected = (
        mask_peak & (eff_zero < 0.0) & (eff_peak > 0.0) & (lag_gain > 0.0) & off_diag
    )
    mask_polarity_corrected_sig_lag = mask_polarity_corrected & mask_lag

    edge_category = np.full((n_channels, n_channels), "non_significant", dtype=object)
    edge_category[mask_zero_lag_shared] = "zero_lag_shared"
    edge_category[mask_broad_shared] = "broad_shared"
    edge_category[mask_directed_forward] = "directed_forward"
    edge_category[mask_directed_backward] = "directed_backward"

    # 节点净流出/净流入角色（Source Hub > 0, Sink Hub < 0）
    sig_dla = np.where(mask_peak & off_diag, dla, 0.0)
    node_net_dla = sig_dla.sum(axis=1)

    def _bidir_stats(dir_mask: np.ndarray) -> tuple[float, float]:
        fi, fj = np.where(dir_mask)
        if len(fi) == 0:
            return float("nan"), float("nan")
        rev_t = tau_star_ms[fj, fi]
        fwd_t = tau_star_ms[fi, fj]
        return float(np.mean(rev_t < 0.0)), float(np.mean(np.abs(fwd_t + rev_t)))

    sign_consistent_rate, mean_bidir_mismatch_ms = _bidir_stats(mask_directed_forward)
    sign_consistent_bidir, mean_mismatch_bidir = _bidir_stats(mask_directed_bidir)

    return {
        "zero_lag_idx": zero_idx,
        "delta0_ms": float(delta0_ms),
        "alpha": float(alpha),
        "bidir_tol_ms": float(bidir_tol_ms),
        "require_bidirectional": bool(require_bidirectional),
        "best_lag_idx": best_lag_idx,
        "tau_star_ms": tau_star_ms,
        "tau_star_samples": tau_star_samples,
        "auc_zero": auc_zero,
        "eff_zero": eff_zero,
        "abs_eff_zero": abs_eff_zero,
        "auc_peak": auc_peak,
        "eff_peak": eff_peak,
        "abs_eff_peak": abs_eff_peak,
        "eff_pos_peak": eff_pos_peak,
        "eff_neg_peak": eff_neg_peak,
        "debiased_abs_eff_peak": debiased_abs_eff_peak,
        "debiased_abs_eff_zero": debiased_abs_eff_zero,
        "debiased_lag_gain": debiased_lag_gain,
        "debiased_eff_peak_signed": debiased_eff_peak_signed,
        "lag_gain": lag_gain,
        "dla": dla,
        "q_peak": q_peak,
        "q_lag": q_lag,
        "q_zero": q_zero,
        "mask_peak": mask_peak,
        "mask_lag": mask_lag,
        "mask_zero": mask_zero,
        "mask_directed_unidir": mask_directed_unidir,
        "mask_directed_bidir": mask_directed_bidir,
        "mask_directed_mutual_fdr": mask_directed_mutual_fdr,
        "mask_directed_forward": mask_directed_forward,
        "mask_directed_backward": mask_directed_backward,
        "mask_directed_positive": mask_directed_positive,
        "mask_directed_negative": mask_directed_negative,
        "mask_directed_bidir_positive": mask_directed_bidir_positive,
        "mask_directed_bidir_negative": mask_directed_bidir_negative,
        "mask_zero_lag_shared": mask_zero_lag_shared,
        "mask_broad_shared": mask_broad_shared,
        "mask_polarity_corrected": mask_polarity_corrected,
        "mask_polarity_corrected_sig_lag": mask_polarity_corrected_sig_lag,
        "edge_category": edge_category,
        "node_net_dla": node_net_dla,
        "diag_auc": np.diag(auc_zero).copy(),
        "bidirectional_sign_consistency": sign_consistent_rate,
        "bidirectional_mismatch_ms": mean_bidir_mismatch_ms,
        "bidirectional_sign_consistency_bidir": sign_consistent_bidir,
        "bidirectional_mismatch_ms_bidir": mean_mismatch_bidir,
    }


def compute_haufe_bi_timegal(
    lag_gal: np.ndarray,
    tau_star_samples: np.ndarray,
    mask_peak: np.ndarray,
    haufe_patterns: np.ndarray,
    best_lag_idx: np.ndarray | None = None,
    lag_samples: np.ndarray | None = None,
    eps: float = 1e-12,
) -> dict:
    """计算双端 Haufe 前向激活模式滞后对齐动态耦合张量 Lag-TimeGAL(i -> j, t)。

    公式：
        a_hat_i(t) = |a_i(t)| / (||a_i||_2 + eps)
        Lag-TimeGAL(i -> j, t) = M_peak(i, j) * (G(i, j, tau*_ij) - 0.5)
                                 * sqrt(a_hat_i(t) * a_hat_j(t + tau*_ij))

    其中移位超出核心特征窗 [0, L-1] 的边界点按 0 处理，确保仅在双端同时存在前向激活的
    因果对应时刻点亮，彻底消除原版 TimeGAL 的单端偏置。
    """
    G = np.asarray(lag_gal, dtype=np.float64)
    shifts_mat = np.asarray(tau_star_samples, dtype=int)
    mask = np.asarray(mask_peak, dtype=bool)
    patterns = np.asarray(haufe_patterns, dtype=np.float64)

    n_channels = G.shape[0]
    win_len = patterns.shape[1]
    if patterns.shape[0] != n_channels:
        raise ValueError("haufe_patterns 电极数与 lag_gal 不一致。")

    if best_lag_idx is None:
        if lag_samples is None:
            raise ValueError("未提供 best_lag_idx 时，必须提供 lag_samples。")
        lag_arr = np.asarray(lag_samples, dtype=int)
        shift_to_idx = {int(s): idx for idx, s in enumerate(lag_arr)}
        best_idx = np.vectorize(lambda s: shift_to_idx[int(s)])(shifts_mat)
    else:
        best_idx = np.asarray(best_lag_idx, dtype=int)

    ii, jj = np.meshgrid(np.arange(n_channels), np.arange(n_channels), indexing="ij")
    eff_peak = G[ii, jj, best_idx] - 0.5

    norms = np.linalg.norm(patterns, axis=1, keepdims=True) + float(eps)
    a_hat = np.abs(patterns) / norms  # (C, L)

    tensor = np.zeros((n_channels, n_channels, win_len), dtype=np.float64)
    for i in range(n_channels):
        for j in range(n_channels):
            if i == j or not mask[i, j]:
                continue
            shift = int(shifts_mat[i, j])
            a_j_shifted = np.zeros(win_len, dtype=np.float64)
            # a_j(t + shift): 对于源时刻 t，取目标电极 t + shift 处的值
            if shift == 0:
                a_j_shifted[:] = a_hat[j]
            elif shift > 0:
                if shift < win_len:
                    a_j_shifted[: win_len - shift] = a_hat[j, shift:]
            else:
                neg_s = -shift
                if neg_s < win_len:
                    a_j_shifted[neg_s:] = a_hat[j, : win_len - neg_s]
            geom_mean = np.sqrt(a_hat[i] * a_j_shifted)
            tensor[i, j, :] = eff_peak[i, j] * geom_mean

    return {
        "lag_timegal": tensor,
        "haufe_patterns_norm": a_hat,
        "eff_peak": eff_peak,
    }


def _fit_sphere_head(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    """对头坐标系 3D 传感器坐标（m）拟合最小二乘球心与半径。"""
    A = np.column_stack([2.0 * xyz, np.ones(len(xyz), dtype=np.float64)])
    b = np.sum(xyz * xyz, axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    center = sol[:3]
    radius = float(np.sqrt(max(sol[3] + np.dot(center, center), 1e-8)))
    return center, radius


def compute_geodesic_distance_matrix(
    info: mne.Info,
    picks: list[int] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """基于 3D head 坐标（单位 m）计算电极间球面测地距离矩阵（单位 cm）与 3D 坐标。"""
    if picks is None:
        pick_idx = mne.pick_types(info, eeg=True, exclude=[])
    else:
        pick_idx = np.asarray(picks, dtype=int)
    xyz = np.array([info["chs"][idx]["loc"][:3] for idx in pick_idx], dtype=np.float64)
    center, radius_m = _fit_sphere_head(xyz)
    vecs = xyz - center[None, :]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-12)
    cos_theta = np.clip(unit @ unit.T, -1.0, 1.0)
    angles = np.arccos(cos_theta)
    np.fill_diagonal(angles, 0.0)
    dist_cm = radius_m * angles * 100.0
    return dist_cm, xyz


def compute_baseline_spatial_correlation(
    epochs: mne.BaseEpochs,
    dist_cm: np.ndarray,
    baseline_window: tuple[float, float] = (-0.20, 0.0),
    short_cm: float = 6.0,
    long_cm: float = 10.0,
) -> dict:
    """量化刺激前无任务基线窗内的跨电极自发空间相关 |r|，独立衡量容积传导去混叠效果。

    与任务窗解码 AUC 不同，刺激前基线窗（如 [-200, 0] ms）不含条件诱发 ERP，
    因此短距离 (<6 cm) 相关系数的下降可直接反映表面拉普拉斯 CSD 对瞬时空间弥散的压制，
    而不与任务局灶源信噪比提升混杂。
    """
    t_lo = max(float(baseline_window[0]), float(epochs.tmin))
    t_hi = min(float(baseline_window[1]), float(epochs.tmax))
    base_ep = epochs.copy().crop(t_lo, t_hi)
    data = base_ep.get_data(copy=True)  # (N, C, T_base)
    n_trials, n_ch, n_t = data.shape
    flat = data.transpose(1, 0, 2).reshape(n_ch, n_trials * n_t)
    corr = np.corrcoef(flat)
    abs_corr = np.abs(corr)
    off = ~np.eye(n_ch, dtype=bool)
    short_mask = off & (dist_cm < float(short_cm))
    long_mask = off & (dist_cm >= float(long_cm))
    return {
        "abs_corr_matrix": abs_corr,
        "mean_offdiag_abs_r": float(np.mean(abs_corr[off])),
        "short_lt6cm_abs_r": float(np.mean(abs_corr[short_mask])),
        "long_ge10cm_abs_r": float(np.mean(abs_corr[long_mask])),
    }


def compute_sensor_2d_positions(
    info: mne.Info,
    picks: list[int] | np.ndarray | None = None,
) -> np.ndarray:
    """将 head 坐标系 3D 电极位置按方位等距投影映射到标准二维头皮平面（无头、无副作用）。"""
    if picks is None:
        pick_idx = mne.pick_types(info, eeg=True, exclude=[])
    else:
        pick_idx = np.asarray(picks, dtype=int)
    xyz = np.array([info["chs"][idx]["loc"][:3] for idx in pick_idx], dtype=np.float64)
    center, _ = _fit_sphere_head(xyz)
    vecs = xyz - center[None, :]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-12)

    # 球面方位等距投影（与 MNE topomap 几何一致：x=右，y=前，z=顶）
    theta = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))  # 距头顶极角 [0, pi]
    phi = np.arctan2(unit[:, 1], unit[:, 0])
    r = theta / (0.5 * np.pi)
    x2d = r * np.cos(phi)
    y2d = r * np.sin(phi)
    # 归一化至头圆半径约 0.86 内，便于静态图与交互 SVG 统一绘制
    max_r = float(np.max(np.hypot(x2d, y2d)))
    scale = 0.84 / max(max_r, 1e-6)
    return np.column_stack([x2d * scale, y2d * scale])


def _lobe_rank_and_label(ch_name: str) -> tuple[int, str]:
    """根据标准 10-20 电极命名划分脑区顺序：枕叶 → 颞枕/顶叶 → 顶中央/中央 → 额叶。"""
    u = ch_name.upper()
    if u.startswith(("O", "IZ")):
        return (0, "枕叶 (O)")
    if u.startswith(("PO", "P", "TP", "T")):
        return (1, "颞枕/顶叶 (PO/P/T)")
    if u.startswith(("CP", "C")):
        return (2, "顶中央 (CP/C)")
    if u.startswith(("FC", "FT")):
        return (3, "额中央 (FC/FT)")
    return (4, "额叶 (F/FP)")


def sort_channels_anatomically(
    ch_names: list[str],
    info: mne.Info | None = None,
) -> tuple[np.ndarray, list[str], list[dict]]:
    """按脑区解剖顺序（枕叶 O → 颞枕 PO/P → 顶中央 CP/C → 额叶 F/FP）排序电极。"""
    xyz_map: dict[str, np.ndarray] = {}
    if info is not None:
        for ch in info["chs"]:
            xyz_map[ch["ch_name"]] = np.asarray(ch["loc"][:3], dtype=np.float64)

    def sort_key(idx: int) -> tuple:
        name = ch_names[idx]
        rank, _ = _lobe_rank_and_label(name)
        if name in xyz_map:
            x, y, _ = xyz_map[name]
            # 同一脑区内从后到前（y 升序）、从左到右（x 升序）排列
            return (rank, round(float(y), 3), round(float(x), 3), name)
        return (rank, 0.0, 0.0, name)

    order = np.array(sorted(range(len(ch_names)), key=sort_key), dtype=int)
    ordered_names = [ch_names[i] for i in order]

    groups: list[dict] = []
    for pos, name in enumerate(ordered_names):
        _, label = _lobe_rank_and_label(name)
        if not groups or groups[-1]["label"] != label:
            groups.append({"label": label, "start": pos, "end": pos + 1})
        else:
            groups[-1]["end"] = pos + 1
    return order, ordered_names, groups
