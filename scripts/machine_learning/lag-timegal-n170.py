"""阶段二：真实头皮 EEG（ERP-CORE N170 sub-001）完整 M0–M5 消融实验与交互数据导出。

流程位置：Raw（EEGLAB，1024 Hz）→ 预处理（标记 EOG、设置 colin27_1020 蒙太奇、0.1–30 Hz 带通、
双极 EOG 引导 ICA 去眼动、平均参考 AvgRef / 表面拉普拉斯 CSD 空间滤波）→ Epochs（[-0.20, 0.60] s，
基线 [-0.20, 0.00] s，防混叠多相重采样至 256 Hz 并校验与 1024 Hz 一致性）→ M0–M5 逐项消融
→ 闭式并行精确置换与 FDR / 双向门控 → 双端 Haufe 对齐张量 Lag-TimeGAL → 出版级静态图与 Web JSON。

数据集：ERP-CORE N170 ``sub-001``（约 94 MB，face vs scrambled_face，30 导 10-20 EEG + 3 EOG）。
默认仅使用本地缓存；首次运行且确认授权后使用 ``--download`` 参数下载该单被试数据。
随机种子：统一固定为 ``42``，全部消融模型共用完全相同的 5 折分层交叉验证划分。

单位与坐标系：
- 内部电位：AvgRef 为 ``V``，CSD 为 ``V/m²``；绘图换算为 ``µV`` / ``µV/m²``；
- 时间：``s``（滞后与图注按 ``ms`` 显示）；
- 电极坐标：``colin27_1020``（``head`` 坐标系，单位 ``m``），球面测地距离以 ``cm`` 表示。

运行方式：
    python scripts/machine_learning/lag-timegal-n170.py
    # 如本地尚未缓存 ERP-CORE-N170 sub-001（约 94 MB）：
    python scripts/machine_learning/lag-timegal-n170.py --download
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Wedge
import mne
from mne.channels import make_standard_montage
from mne.decoding import GeneralizingEstimator
from mne.io import read_raw_eeglab
from mne.preprocessing import ICA
import numpy as np
import pooch
import scipy
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import lag_timegal_core as core  # noqa: E402

# 与 MNE-Python 官方 GAL 教程 (60_gal_decoding) 一致的单被试数据地址与 SHA-256
URLS = {
    "sub-001_task-N170_eeg.fdt": (
        "https://data.nemar.org/nm000132/v1.1.1/sub-001/eeg/sub-001_task-N170_eeg.fdt",
        "sha256:08406f3c6b4a869dc8f67c9acc233a91993bae1b04b7dee5bc0521677ed8949b",
    ),
    "sub-001_task-N170_eeg.set": (
        "https://data.nemar.org/nm000132/v1.1.1/sub-001/eeg/sub-001_task-N170_eeg.set",
        "sha256:9c53dbdc3b469934a5eb6e9f01e59090dd47aeb495b8f21ceca03670991e5b11",
    ),
    "sub-001_task-N170_events.tsv": (
        "https://raw.githubusercontent.com/nemarDatasets/nm000132/v1.1.1/"
        "sub-001/eeg/sub-001_task-N170_events.tsv",
        "sha256:07c87e728d097b0deb05b17d77bbdbd22ef58105111b0b56e659a767b9421e34",
    ),
}

N170_PARAMS = {
    "dataset": "ERP-CORE N170 sub-001",
    "seed": 42,
    "bandpass_Hz": [0.1, 30.0],
    "original_sfreq_Hz": 1024.0,
    "target_sfreq_Hz": 256.0,
    "tmin_s": -0.20,
    "tmax_s": 0.60,
    "baseline_s": [-0.20, 0.0],
    "window_s": [0.05, 0.25],
    "max_lag_ms": 60.0,
    "delta0_ms": 8.0,
    "cv_splits": 5,
    "n_permutations": 1000,
    "fdr_alpha": 0.05,
    "bidir_tol_ms": 20.0,
    "csd_params": {"stiffness": 4, "lambda2": 1e-5, "n_legendre_terms": 50},
    "ica_params": {
        "n_components": 20,
        "method": "fastica",
        "max_iter": 500,
        "fit_bandpass_Hz": [1.0, 30.0],
        "eog_measure": "correlation",
        "eog_corr_threshold": 0.35,
    },
}


def locate_or_download_n170(download: bool = False) -> Path:
    """定位本地 ERP-CORE-N170 sub-001 缓存目录；仅当显式传入 --download 时下载。"""
    data_dir = mne.datasets.default_path() / "ERP-CORE-N170" / "sub-001" / "eeg"
    missing = [fname for fname in URLS if not (data_dir / fname).is_file()]
    if missing:
        if not download:
            raise FileNotFoundError(
                f"未找到本地 ERP-CORE-N170 数据文件：{missing}（目录：{data_dir}）。"
                "请确认下载（约 94 MB）后使用 --download 参数运行此脚本。"
            )
        data_dir.mkdir(parents=True, exist_ok=True)
        for fname, (url, known_hash) in URLS.items():
            pooch.retrieve(url=url, known_hash=known_hash, path=data_dir, fname=fname)
    return data_dir


def load_n170_dual_tracks(data_dir: Path) -> dict:
    """读取 ERP-CORE N170 sub-001 并构建 AvgRef 与 CSD 双轨 Epochs（256 Hz + 1024 Hz 校验副本）。"""
    raw = read_raw_eeglab(data_dir / "sub-001_task-N170_eeg.set", preload=True, verbose=False)
    # 原始 EEGLAB 将 3 路眼电标成 EEG；重参考前改标为 eog
    raw.set_channel_types(
        {name: "eog" for name in ("HEOG_left", "HEOG_right", "VEOG_lower")}
    )
    raw.set_montage(make_standard_montage("colin27_1020"), match_case=False)

    # 0.1–30.0 Hz 零相移 FIR 带通：0.1 Hz 去慢漂移保留 N170/P100 形态，30 Hz 抑制肌电与工频；
    # 30 Hz 远低于目标采样率 256 Hz 的奈奎斯特频率 (128 Hz)，确保后续重采样无混叠。
    raw_0p1 = raw.copy().filter(
        N170_PARAMS["bandpass_Hz"][0],
        N170_PARAMS["bandpass_Hz"][1],
        fir_design="firwin",
        verbose=False,
    )
    # 全脑平均参考（average reference）SSP 投影器并应用
    raw_0p1.set_eeg_reference(projection=True, verbose=False).apply_proj()

    # 无监督 EOG 引导 ICA 去眼动（严格不接触任何试次标签 y）：
    # 1) 按 ERP-CORE 标准在副本上构造双极眼电导联 HEOG_bipolar (HEOG_left - HEOG_right)
    #    与 VEOG_bipolar (FP2 - VEOG_lower)，在 1.0–30.0 Hz 高通副本上拟合 20 成分 FastICA；
    # 2) 用 MNE 原生 correlation 阈值 (|r| >= 0.35) 自动识别垂直眨眼与水平扫视成分；
    # 3) 将解混权重应用回 0.1–30.0 Hz 连续信号，保留完整低频 ERP 形态。
    ica_cfg = N170_PARAMS["ica_params"]
    raw_bi = mne.set_bipolar_reference(
        raw.copy(),
        anode=["HEOG_left", "FP2"],
        cathode=["HEOG_right", "VEOG_lower"],
        ch_name=["HEOG_bipolar", "VEOG_bipolar"],
        drop_refs=False,
        verbose=False,
    )
    raw_bi.set_channel_types({"HEOG_bipolar": "eog", "VEOG_bipolar": "eog"})
    raw_ica_fit = raw_bi.filter(
        ica_cfg["fit_bandpass_Hz"][0],
        ica_cfg["fit_bandpass_Hz"][1],
        fir_design="firwin",
        verbose=False,
    )
    raw_ica_fit.set_eeg_reference(projection=True, verbose=False).apply_proj()

    ica = ICA(
        n_components=ica_cfg["n_components"],
        method=ica_cfg["method"],
        random_state=N170_PARAMS["seed"],
        max_iter=ica_cfg["max_iter"],
        verbose=False,
    )
    ica.fit(raw_ica_fit, picks="eeg", verbose=False)
    eog_inds, eog_scores = ica.find_bads_eog(
        raw_ica_fit,
        ch_name=["HEOG_bipolar", "VEOG_bipolar"],
        measure=ica_cfg["eog_measure"],
        threshold=ica_cfg["eog_corr_threshold"],
        verbose=False,
    )
    ica.exclude = sorted(int(idx) for idx in set(eog_inds))
    raw_0p1_ica = ica.apply(raw_0p1.copy(), verbose=False)

    # 量化前额电极（FP1/FP2/F3/F4/Fz）在 ICA 去眼动前后的全局 RMS 下降
    frontal_chs = [c for c in ("FP1", "FP2", "F3", "F4", "Fz") if c in raw_0p1.ch_names]
    rms_before_uV = float(
        np.sqrt(np.mean(raw_0p1.get_data(picks=frontal_chs) ** 2)) * 1e6
    )
    rms_after_uV = float(
        np.sqrt(np.mean(raw_0p1_ica.get_data(picks=frontal_chs) ** 2)) * 1e6
    )
    ica_summary = {
        "n_components": int(ica.n_components_),
        "excluded_ics": ica.exclude,
        "heog_bipolar_scores": [round(float(v), 4) for v in eog_scores[0]],
        "veog_bipolar_scores": [round(float(v), 4) for v in eog_scores[1]],
        "eog_corr_threshold": float(ica_cfg["eog_corr_threshold"]),
        "frontal_channels": frontal_chs,
        "frontal_rms_before_uV": rms_before_uV,
        "frontal_rms_after_uV": rms_after_uV,
        "frontal_rms_reduction_ratio": float(1.0 - rms_after_uV / max(rms_before_uV, 1e-12)),
    }

    events_tsv = np.genfromtxt(
        data_dir / "sub-001_task-N170_events.tsv",
        delimiter="\t",
        names=True,
        dtype=None,
        encoding="utf-8",
    )
    is_target = (events_tsv["trial_type"] == "stimulus") & np.isin(
        events_tsv["event_type"], ("face", "scrambled_face")
    )
    events_tsv = events_tsv[is_target]
    event_id = dict(face=1, scrambled_face=2)
    # events 第 0 列是原始采样点索引（不是秒）
    events = np.column_stack(
        (
            events_tsv["sample"],
            np.zeros(len(events_tsv), dtype=int),
            np.where(events_tsv["event_type"] == "face", 1, 2),
        )
    ).astype(int)

    # 完整 [-0.20, 0.60] s 试次窗口覆盖 [0.05-0.06, 0.25+0.06] s 滞后保护区；基线 [-0.20, 0.00] s
    epoch_kwargs = dict(
        events=events,
        event_id=event_id,
        tmin=N170_PARAMS["tmin_s"],
        tmax=N170_PARAMS["tmax_s"],
        baseline=tuple(N170_PARAMS["baseline_s"]),
        picks="eeg",
        preload=True,
        verbose=False,
    )
    epochs_avg_1024 = mne.Epochs(raw_0p1, **epoch_kwargs)
    epochs_ica_avg_1024 = mne.Epochs(raw_0p1_ica, **epoch_kwargs)

    # 表面拉普拉斯去混叠主轨（MNE 原生球面样条 CSD，单位 V/m²，独立副本不改动 AvgRef）
    epochs_csd_1024 = mne.preprocessing.compute_current_source_density(
        epochs_avg_1024, **N170_PARAMS["csd_params"], copy=True, verbose=False
    )
    epochs_ica_csd_1024 = mne.preprocessing.compute_current_source_density(
        epochs_ica_avg_1024, **N170_PARAMS["csd_params"], copy=True, verbose=False
    )

    # 逐试次独立防混叠重采样至 256 Hz（各试次互相独立，不存在跨 CV 折数据泄露）
    target_sf = N170_PARAMS["target_sfreq_Hz"]
    epochs_avg_256 = epochs_avg_1024.copy().resample(target_sf, npad="auto", verbose=False)
    epochs_csd_256 = epochs_csd_1024.copy().resample(target_sf, npad="auto", verbose=False)
    epochs_ica_avg_256 = epochs_ica_avg_1024.copy().resample(target_sf, npad="auto", verbose=False)
    epochs_ica_csd_256 = epochs_ica_csd_1024.copy().resample(target_sf, npad="auto", verbose=False)

    y = (epochs_avg_256.events[:, 2] == event_id["face"]).astype(int)
    return {
        "epochs_avg_256": epochs_avg_256,
        "epochs_csd_256": epochs_csd_256,
        "epochs_ica_avg_256": epochs_ica_avg_256,
        "epochs_ica_csd_256": epochs_ica_csd_256,
        "epochs_avg_1024": epochs_avg_1024,
        "epochs_csd_1024": epochs_csd_1024,
        "ica_summary": ica_summary,
        "y": y,
        "ch_names": list(epochs_avg_256.ch_names),
        "info": epochs_avg_256.info.copy(),
    }


def run_official_zero_lag_baseline(
    epochs: mne.BaseEpochs,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int = 42,
    benchmark_perm_trials: int = 5,
) -> dict:
    """运行官方基线风格（StandardScaler + LogisticRegression + 零滞后 GeneralizingEstimator）。"""
    t0 = time.perf_counter()
    feat_ep = epochs.copy().crop(N170_PARAMS["window_s"][0], N170_PARAMS["window_s"][1])
    X = feat_ep.get_data(copy=True)
    n_trials, n_ch, n_times = X.shape
    d2 = core.make_second_diff_matrix(n_times)

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(solver="liblinear", random_state=seed),
    )
    sensor_gen = GeneralizingEstimator(
        clf, scoring="roc_auc", n_jobs=1, axis=1, verbose=False
    )

    fold_scores = []
    fold_weights = np.empty((len(splits), n_ch, n_times), dtype=np.float64)
    for k, (tr, te) in enumerate(splits):
        sensor_gen.fit(X[tr], y[tr])
        fold_scores.append(sensor_gen.score(X[te], y[te]))
        for i in range(n_ch):
            # 提取各源电极逻辑回归权重以量化时间平滑度
            lr = sensor_gen.estimators_[i].named_steps["logisticregression"]
            fold_weights[k, i] = lr.coef_.ravel()

    fold_scores_arr = np.asarray(fold_scores, dtype=np.float64)
    mean_scores = fold_scores_arr.mean(axis=0)
    fit_elapsed_s = time.perf_counter() - t0

    mean_weights = fold_weights.mean(axis=0)
    w_norms = np.linalg.norm(mean_weights, axis=1) + 1e-12
    w_roughness = np.linalg.norm(mean_weights @ d2.T, axis=1) / w_norms

    # 官方单端硬阈值 TimeGAL (|AUC-0.5| > 0.1, |r| > 0.25)
    X_c = X - X.mean(axis=0, keepdims=True)
    y_c = y.astype(np.float64) - float(np.mean(y))
    corr = np.einsum("n,nct->ct", y_c, X_c) / np.maximum(
        np.sqrt(np.sum(y_c**2) * np.sum(X_c**2, axis=0)), 1e-18
    )
    off_diag = ~np.eye(n_ch, dtype=bool)
    hard_mask = (np.abs(mean_scores - 0.5) > 0.1) & off_diag
    timegal = np.zeros((n_ch, n_ch, n_times), dtype=np.float64)
    rel_t = np.abs(corr) > 0.25
    for i in range(n_ch):
        for j in range(n_ch):
            if hard_mask[i, j]:
                timegal[i, j, :] = (mean_scores[i, j] - 0.5) * (rel_t[i] * np.abs(corr[i]))

    # 实测少量重训置换耗时，以客观外推 1000 次朴素重训成本（不编造数据）
    rng = np.random.default_rng(seed)
    t_p0 = time.perf_counter()
    for _ in range(benchmark_perm_trials):
        y_p = rng.permutation(y)
        for tr, te in splits:
            if len(np.unique(y_p[tr])) == 2 and len(np.unique(y_p[te])) == 2:
                sensor_gen.fit(X[tr], y_p[tr]).score(X[te], y_p[te])
    measured_perm_s = time.perf_counter() - t_p0
    est_1000_zero_lag_perm_s = measured_perm_s * (
        float(N170_PARAMS["n_permutations"]) / float(benchmark_perm_trials)
    )

    return {
        "auc_matrix": mean_scores,
        "fold_scores": fold_scores_arr,
        "mean_weights": mean_weights,
        "weight_roughness": w_roughness,
        "label_signal_corr": corr,
        "hard_mask_01": hard_mask,
        "timegal_mne": timegal,
        "fit_elapsed_s": float(fit_elapsed_s),
        "measured_perm_trials": int(benchmark_perm_trials),
        "measured_perm_s": float(measured_perm_s),
        "est_n_perm_zero_lag_s": float(est_1000_zero_lag_perm_s),
        "times_s": feat_ep.times.copy(),
    }


def _summarize_ablation_row(
    model_id: str,
    name: str,
    auc_mat: np.ndarray,
    diag_auc: np.ndarray,
    dist_cm: np.ndarray,
    weight_roughness: np.ndarray,
    n_sig_edges: int,
    n_directed_edges: int | None,
    n_polarity_corrected: int | None,
    mean_lag_gain: float | None,
    bidir_consistency: float | None,
    fit_elapsed_s: float,
    perm_elapsed_s: float | None,
    perm_time_note: str,
    m0_short_eff: float,
    debiased_abs_eff_mat: np.ndarray | None = None,
    n_directed_positive: int | None = None,
    n_directed_negative: int | None = None,
) -> dict:
    """统一汇总每组消融实验的可比核心指标（含去偏效应量与正/反极性拆解）。"""
    n_ch = auc_mat.shape[0]
    off = ~np.eye(n_ch, dtype=bool)
    abs_eff = np.abs(auc_mat - 0.5)
    short_mask = off & (dist_cm < 6.0)
    mid_mask = off & (dist_cm >= 6.0) & (dist_cm < 10.0)
    long_mask = off & (dist_cm >= 10.0)

    short_eff = float(np.mean(abs_eff[short_mask]))
    mid_eff = float(np.mean(abs_eff[mid_mask]))
    long_eff = float(np.mean(abs_eff[long_mask]))
    deb_mean = (
        None
        if debiased_abs_eff_mat is None
        else float(np.mean(debiased_abs_eff_mat[off]))
    )
    deb_short = (
        None
        if debiased_abs_eff_mat is None
        else float(np.mean(debiased_abs_eff_mat[short_mask]))
    )
    deb_long = (
        None
        if debiased_abs_eff_mat is None
        else float(np.mean(debiased_abs_eff_mat[long_mask]))
    )
    return {
        "model_id": model_id,
        "name": name,
        "within_sensor_auc_mean": float(np.mean(diag_auc)),
        "within_sensor_auc_max": float(np.max(diag_auc)),
        "offdiag_auc_mean": float(np.mean(auc_mat[off])),
        "offdiag_abs_eff_mean": float(np.mean(abs_eff[off])),
        "debiased_offdiag_abs_eff_mean": deb_mean,
        "debiased_short_lt6cm_abs_eff": deb_short,
        "debiased_long_ge10cm_abs_eff": deb_long,
        "offdiag_abs_eff_p95": float(np.quantile(abs_eff[off], 0.95)),
        "short_lt6cm_abs_eff": short_eff,
        "mid_6_10cm_abs_eff": mid_eff,
        "long_ge10cm_abs_eff": long_eff,
        "short_suppression_vs_m0": float(1.0 - short_eff / max(m0_short_eff, 1e-12)),
        "long_to_short_ratio": float(long_eff / max(short_eff, 1e-12)),
        "weight_roughness_mean": float(np.mean(weight_roughness)),
        "n_selected_edges": int(n_sig_edges),
        "n_directed_forward_edges": None if n_directed_edges is None else int(n_directed_edges),
        "n_directed_positive_edges": (
            None if n_directed_positive is None else int(n_directed_positive)
        ),
        "n_directed_negative_edges": (
            None if n_directed_negative is None else int(n_directed_negative)
        ),
        "n_polarity_corrected_edges": (
            None if n_polarity_corrected is None else int(n_polarity_corrected)
        ),
        "mean_lag_gain_offdiag": None if mean_lag_gain is None else float(mean_lag_gain),
        "bidirectional_sign_consistency": (
            None
            if (bidir_consistency is None or not np.isfinite(bidir_consistency))
            else float(bidir_consistency)
        ),
        "fit_elapsed_s": float(fit_elapsed_s),
        "perm_elapsed_s": None if perm_elapsed_s is None else float(perm_elapsed_s),
        "perm_time_note": perm_time_note,
    }


def _compute_distance_profile(
    abs_eff_mat: np.ndarray, dist_cm: np.ndarray, bin_edges: np.ndarray
) -> dict:
    """按 3D 球面测地距离分箱统计效应均值、中位数与四分位带。"""
    off = ~np.eye(abs_eff_mat.shape[0], dtype=bool)
    d = dist_cm[off]
    v = abs_eff_mat[off]
    centers, means, q25, q75, counts = [], [], [], [], []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (d >= lo) & (d < hi) if hi < bin_edges[-1] else (d >= lo) & (d <= hi)
        if np.any(mask):
            centers.append(float(0.5 * (lo + hi)))
            means.append(float(np.mean(v[mask])))
            q25.append(float(np.quantile(v[mask], 0.25)))
            q75.append(float(np.quantile(v[mask], 0.75)))
            counts.append(int(np.sum(mask)))
    return {
        "bin_centers_cm": centers,
        "mean_abs_eff": means,
        "q25": q25,
        "q75": q75,
        "counts": counts,
    }


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_fig1_microscope_and_decay(
    out_dir: Path,
    ch_names: list[str],
    info: mne.Info,
    dist_cm: np.ndarray,
    m0_auc: np.ndarray,
    m1_auc: np.ndarray,
    m2_auc: np.ndarray,
    m4_dec: dict,
) -> dict:
    """图 1：上下三角容积传导剥离显微镜矩阵 + 3D 球面测地距离衰减曲线。"""
    order, ordered_names, groups = core.sort_channels_anatomically(ch_names, info)
    n_ch = len(order)

    # 构造上下三角融合矩阵（origin="lower" 时 r > c 位于视觉左上三角，c > r 位于视觉右下三角）：
    # 视觉上三角 = M0 (AvgRef 零滞后)，视觉下三角 = M4 (CSD + Lag-TimeGAL FDR 门控)
    m0_ord = (m0_auc - 0.5)[np.ix_(order, order)]
    m4_sig_ord = np.where(m4_dec["mask_peak"], m4_dec["eff_peak"], 0.0)[np.ix_(order, order)]
    combined = np.zeros((n_ch, n_ch), dtype=np.float64)
    upper_vis_r, upper_vis_c = np.tril_indices(n_ch, k=-1)  # r > c -> 左上
    lower_vis_r, lower_vis_c = np.triu_indices(n_ch, k=1)   # c > r -> 右下
    combined[upper_vis_r, upper_vis_c] = m0_ord[upper_vis_r, upper_vis_c]
    combined[lower_vis_r, lower_vis_c] = m4_sig_ord[lower_vis_r, lower_vis_c]
    np.fill_diagonal(combined, np.nan)

    fig, axes = plt.subplots(
        1, 2, figsize=(15.6, 6.6), gridspec_kw={"width_ratios": [1.18, 1.0]}, facecolor="white"
    )

    # 左图：上下三角矩阵
    ax = axes[0]
    vmax = float(max(0.25, np.nanmax(np.abs(combined))))
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad(color="#1e293b")
    im = ax.imshow(
        combined, origin="lower", cmap=cmap, vmin=-vmax, vmax=vmax, interpolation="nearest"
    )
    ax.plot([-0.5, n_ch - 0.5], [-0.5, n_ch - 0.5], color="#0f172a", lw=1.6)
    for g in groups[:-1]:
        b = g["end"] - 0.5
        ax.axhline(b, color="#334155", lw=0.7, ls="--", alpha=0.55)
        ax.axvline(b, color="#334155", lw=0.7, ls="--", alpha=0.55)
    ax.set_xticks(np.arange(n_ch))
    ax.set_xticklabels(ordered_names, rotation=90, fontsize=7.5)
    ax.set_yticks(np.arange(n_ch))
    ax.set_yticklabels(ordered_names, fontsize=7.5)
    ax.set_xlabel("目标电极 (Test，按枕→颞枕→顶中→额排序)")
    ax.set_ylabel("源电极 (Train)")
    ax.text(
        0.03, 0.96, "上三角：M0 官方 AvgRef 零滞后 GAL",
        transform=ax.transAxes, va="top", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#94a3b8", alpha=0.92),
    )
    ax.text(
        0.97, 0.04, "下三角：M4 CSD + Lag-TimeGAL (FDR 门控)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#c2410c", alpha=0.92),
    )
    fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, label="跨电极解码效应 (AUC - 0.5)")
    ax.set_title("A. 容积传导“剥离显微镜”上下三角对比矩阵", fontweight="bold")

    # 右图：3D 球面测地距离衰减带图
    ax2 = axes[1]
    bin_edges = np.array([0.0, 4.5, 6.0, 8.0, 10.5, 13.5, 17.0, 24.0])
    prof_m0 = _compute_distance_profile(np.abs(m0_auc - 0.5), dist_cm, bin_edges)
    prof_m1 = _compute_distance_profile(np.abs(m1_auc - 0.5), dist_cm, bin_edges)
    prof_m2 = _compute_distance_profile(np.abs(m2_auc - 0.5), dist_cm, bin_edges)
    prof_m4 = _compute_distance_profile(m4_dec["abs_eff_peak"], dist_cm, bin_edges)

    ax2.axvspan(0.0, 6.0, color="#fee2e2", alpha=0.45, label="短距离容积传导高危区 (< 6 cm)")
    curves = [
        (prof_m0, "#475569", "-", "o", "M0: AvgRef + LR 零滞后"),
        (prof_m1, "#0284c7", "--", "s", "M1: CSD + LR 零滞后"),
        (prof_m2, "#0f766e", "-.", "^", "M2: CSD + SmoothRidge 零滞后"),
        (prof_m4, "#c2410c", "-", "D", "M4: CSD + Lag-GAL 峰值 (τ*)"),
    ]
    for prof, color, ls, mk, label in curves:
        cx = np.array(prof["bin_centers_cm"])
        my = np.array(prof["mean_abs_eff"])
        ax2.plot(cx, my, color=color, ls=ls, marker=mk, lw=2.1, markersize=5.5, label=label)
        if label.startswith("M0") or label.startswith("M4"):
            ax2.fill_between(cx, prof["q25"], prof["q75"], color=color, alpha=0.14)

    ax2.axvline(6.0, color="#dc2626", lw=1.1, ls=":")
    ax2.set_xlim(2.0, 22.0)
    ax2.set_ylim(0.0, max(0.32, max(prof_m0["q75"]) * 1.15))
    ax2.set_xlabel("电极间 3D 球面测地距离 (cm，colin27_1020 head 坐标系)")
    ax2.set_ylabel("跨电极绝对解码效应 |AUC - 0.5|（均值与 IQR 带）")
    ax2.set_title("B. 跨电极效应随 3D 球面距离衰减曲线", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.4, frameon=True, facecolor="white")
    ax2.grid(alpha=0.25)

    fig.suptitle(
        "ERP-CORE N170 (sub-001, Face vs Scrambled Face)：容积传导去混叠与距离衰减分析",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "01-volume-conduction-microscope-and-distance-decay.png")
    return {
        "bin_edges_cm": [float(x) for x in bin_edges],
        "M0": prof_m0,
        "M1": prof_m1,
        "M2": prof_m2,
        "M4": prof_m4,
    }


def _draw_scalp_outline(ax: plt.Axes) -> None:
    """绘制标准二维头皮轮廓（头圆、鼻尖与双耳）。"""
    head = Circle((0.0, 0.0), 1.0, facecolor="#fffdf9", edgecolor="#334155", lw=1.6, zorder=0)
    ax.add_patch(head)
    # 鼻尖
    ax.plot([-0.10, 0.0, 0.10], [0.995, 1.11, 0.995], color="#334155", lw=1.6, zorder=0)
    # 左耳与右耳
    t = np.linspace(-np.pi / 2, np.pi / 2, 40)
    ax.plot(-1.0 - 0.06 * np.cos(t), 0.15 * np.sin(t), color="#334155", lw=1.4, zorder=0)
    ax.plot(1.0 + 0.06 * np.cos(t), 0.15 * np.sin(t), color="#334155", lw=1.4, zorder=0)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.12, 1.20)
    ax.set_aspect("equal")
    ax.axis("off")


def _plot_fig2_directed_scalp_flow(
    out_dir: Path,
    ch_names: list[str],
    pos2d: np.ndarray,
    m0_auc: np.ndarray,
    m4_dec: dict,
) -> None:
    """图 2：左图 M0 官方 Top-15 直线毛线团基线 vs 右图 M5 有向滞后贝塞尔弧线流场头皮图。"""
    n_ch = len(ch_names)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.2), facecolor="white")

    # 左图：官方 M0 AvgRef 零滞后 Top-15 对称直线基线
    ax0 = axes[0]
    _draw_scalp_outline(ax0)
    sym_eff = 0.5 * ((m0_auc - 0.5) + (m0_auc - 0.5).T)
    np.fill_diagonal(sym_eff, 0.0)
    triu = np.triu_indices(n_ch, k=1)
    top_k = 15
    thresh = float(np.sort(np.abs(sym_eff[triu]))[-top_k])
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            v = sym_eff[i, j]
            if abs(v) >= thresh and v != 0:
                ax0.plot(
                    [pos2d[i, 0], pos2d[j, 0]],
                    [pos2d[i, 1], pos2d[j, 1]],
                    color="#dc2626" if v > 0 else "#2563eb",
                    lw=2.0,
                    alpha=0.72,
                    zorder=2,
                )
    diag_m0 = np.diag(m0_auc)
    sc0 = ax0.scatter(
        pos2d[:, 0], pos2d[:, 1], c=diag_m0, cmap="YlOrRd", vmin=0.5, vmax=max(0.85, diag_m0.max()),
        s=140, edgecolor="#1e293b", linewidth=1.0, zorder=4,
    )
    for idx, name in enumerate(ch_names):
        ax0.text(
            pos2d[idx, 0], pos2d[idx, 1] + 0.068, name, ha="center", va="bottom",
            fontsize=7.6, color="#1e293b", fontweight="bold", zorder=5,
        )
    fig.colorbar(sc0, ax=ax0, fraction=0.04, pad=0.02, label="单电极解码 AUC (M0)")
    ax0.set_title(
        "A. M0 官方基线：AvgRef 零滞后 Top-15 直线连线\n（无方向/无滞后，红=同极性，蓝=反极性）",
        fontsize=10.5, fontweight="bold",
    )

    # 右图：M4 CSD 有向滞后贝塞尔弧线流场头皮图（含双环节点图元）
    ax1 = axes[1]
    _draw_scalp_outline(ax1)

    # 1. 先绘制显著零滞后共享边（淡灰虚线，限制最强前 24 条保持画面清爽）
    zero_pairs = []
    for i in range(n_ch):
        for j in range(i + 1, n_ch):
            if m4_dec["mask_zero_lag_shared"][i, j] or m4_dec["mask_zero_lag_shared"][j, i]:
                strength = max(m4_dec["abs_eff_peak"][i, j], m4_dec["abs_eff_peak"][j, i])
                zero_pairs.append((strength, i, j))
    zero_pairs.sort(reverse=True)
    for strength, i, j in zero_pairs[:24]:
        patch = FancyArrowPatch(
            pos2d[i], pos2d[j],
            connectionstyle="arc3,rad=0.14",
            arrowstyle="-",
            linestyle="--",
            linewidth=0.9 + 1.8 * min(strength / 0.35, 1.0),
            color="#94a3b8",
            alpha=0.48,
            zorder=1,
        )
        ax1.add_patch(patch)

    # 2. 绘制显著有向延迟传播边（暖色实线贝塞尔箭头，颜色编码 τ* ms）
    dir_edges = []
    for i in range(n_ch):
        for j in range(n_ch):
            if i != j and m4_dec["mask_directed_forward"][i, j]:
                dir_edges.append(
                    (
                        float(m4_dec["abs_eff_peak"][i, j]),
                        float(m4_dec["tau_star_ms"][i, j]),
                        bool(m4_dec["mask_polarity_corrected"][i, j]),
                        i,
                        j,
                    )
                )
    dir_edges.sort(reverse=True)
    tau_cmap = plt.cm.YlOrRd
    tau_norm = plt.Normalize(vmin=8.0, vmax=60.0)
    shown_dir = dir_edges[:30]
    for rank_idx, (strength, tau_ms, is_pol, i, j) in enumerate(shown_dir):
        p0, p1 = pos2d[i], pos2d[j]
        dist_2d = float(np.hypot(*(p1 - p0)))
        rad = 0.22 + 0.10 * (1.0 - min(dist_2d / 1.6, 1.0))
        if rank_idx % 2 == 1:
            rad = -rad
        color = "#7c3aed" if is_pol else tau_cmap(tau_norm(tau_ms))
        lw = 1.4 + 3.0 * min(strength / 0.35, 1.0)
        alpha = 0.55 + 0.40 * min(strength / 0.35, 1.0)
        arrow = FancyArrowPatch(
            p0, p1,
            connectionstyle=f"arc3,rad={rad:.3f}",
            arrowstyle="-|>,head_length=6.5,head_width=3.8",
            linewidth=lw,
            color=color,
            alpha=alpha,
            shrinkA=10,
            shrinkB=11,
            zorder=3,
        )
        ax1.add_patch(arrow)

    # 3. 电极双环节点图元：外环编码净流出/净流入角色 (DLA)，内圆编码单电极自解码 AUC
    diag_m4 = m4_dec["diag_auc"]
    net_dla = m4_dec["node_net_dla"]
    max_dla = float(max(np.max(np.abs(net_dla)), 1e-6))
    auc_cmap = plt.cm.YlGnBu
    auc_norm = plt.Normalize(vmin=0.50, vmax=max(0.85, float(np.max(diag_m4))))

    for idx, name in enumerate(ch_names):
        x, y = pos2d[idx]
        dla_val = float(net_dla[idx])
        frac = min(abs(dla_val) / max_dla, 1.0)
        ring_color = "#ea580c" if dla_val >= 0 else "#0284c7"
        # 底环
        ax1.add_patch(
            Circle((x, y), 0.062, facecolor="white", edgecolor="#cbd5e1", lw=1.0, zorder=4)
        )
        if frac > 0.05:
            theta2 = 90.0 + 360.0 * frac
            ax1.add_patch(
                Wedge(
                    (x, y), 0.064, 90.0, theta2, width=0.020,
                    facecolor=ring_color, edgecolor="none", zorder=5,
                )
            )
        # 内圆：单电极自解码 AUC
        ax1.add_patch(
            Circle(
                (x, y), 0.043,
                facecolor=auc_cmap(auc_norm(float(diag_m4[idx]))),
                edgecolor="#1e293b", lw=0.8, zorder=6,
            )
        )
        ax1.text(
            x, y + 0.078, name, ha="center", va="bottom",
            fontsize=7.4, color="#0f172a", fontweight="bold", zorder=7,
        )

    sm = plt.cm.ScalarMappable(cmap=tau_cmap, norm=tau_norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax1, fraction=0.04, pad=0.02, label="有向延迟传播滞后 τ* (ms)")

    n_dir_tot = len(dir_edges)
    n_zero_tot = int(m4_dec["mask_zero_lag_shared"].sum())
    n_pol_tot = int(m4_dec["mask_polarity_corrected"].sum())
    ax1.text(
        0.02, -0.05,
        f"灰虚线=零滞后共享 ({n_zero_tot}) | 暖色箭头=有向延迟传播 (共 {n_dir_tot} 条，示 Top {len(shown_dir)})\n"
        f"紫色箭头=极性反转纠正边 (共 {n_pol_tot} 条) | 外环橙=净流出源枢纽 (DLA>0)，蓝=净流入汇枢纽 (DLA<0)",
        transform=ax1.transAxes, fontsize=8.0, color="#334155",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffdf9", edgecolor="#cbd5e1"),
    )
    ax1.set_title(
        "B. M5 方案：CSD + EOG-ICA 双向一致有向弧线流场与双环枢纽图",
        fontsize=10.5, fontweight="bold",
    )

    fig.suptitle(
        "ERP-CORE N170 (sub-001)：静态“毛线团”基线 vs 有向滞后弧线流场对比",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "02-directed-lag-arc-scalp-flow.png")


def _select_exemplar_edge(ch_names: list[str], m4_dec: dict, dist_cm: np.ndarray) -> tuple[int, int, str]:
    """从已通过 FDR 的有向延迟传播边中客观选取典型可视化边（优先同极性正向且双向一致边）。"""
    n_ch = len(ch_names)
    pos_candidates = []
    all_dir_candidates = []
    for i in range(n_ch):
        for j in range(n_ch):
            if i != j and m4_dec["mask_directed_forward"][i, j]:
                score = float(m4_dec["lag_gain"][i, j] * m4_dec["abs_eff_peak"][i, j])
                if dist_cm[i, j] >= 5.0:
                    score *= 1.5
                if m4_dec["tau_star_ms"][j, i] < 0.0:
                    score *= 1.3
                if m4_dec["mask_polarity_corrected"][i, j]:
                    score *= 1.25
                all_dir_candidates.append((score, i, j, "directed_forward"))
                if m4_dec["eff_peak"][i, j] > 0.0:
                    pos_candidates.append((score, i, j, "directed_forward_positive"))
    if pos_candidates:
        pos_candidates.sort(reverse=True)
        _, i, j, tag = pos_candidates[0]
        return i, j, tag
    if all_dir_candidates:
        all_dir_candidates.sort(reverse=True)
        _, i, j, tag = all_dir_candidates[0]
        return i, j, tag

    candidates = []
    # 回退：若真实数据无通过 mask_directed_forward 的边，选最大显著峰值边并诚实标明
    for i in range(n_ch):
        for j in range(n_ch):
            if i != j and m4_dec["mask_peak"][i, j]:
                candidates.append((float(m4_dec["abs_eff_peak"][i, j]), i, j, "fdr_peak_fallback"))
    if candidates:
        candidates.sort(reverse=True)
        _, i, j, tag = candidates[0]
        return i, j, tag

    off = ~np.eye(n_ch, dtype=bool)
    flat_idx = int(np.argmax(np.where(off, m4_dec["abs_eff_peak"], -1.0)))
    return flat_idx // n_ch, flat_idx % n_ch, "max_effect_fallback"


def _plot_fig3_exemplar_tuning_and_alignment(
    out_dir: Path,
    ch_names: list[str],
    m4_lag: dict,
    m4_perm: dict,
    m4_dec: dict,
    m4_bi: dict,
    erp_diff_csd: np.ndarray,
    full_times_s: np.ndarray,
    dist_cm: np.ndarray,
    exemplar: tuple[int, int, str],
) -> None:
    """图 3：典型显著有向边的滞后调谐曲线、Haufe 模式对齐与 CSD 差异波动态对齐。"""
    i_src, i_tgt, reason = exemplar
    src_name, tgt_name = ch_names[i_src], ch_names[i_tgt]
    lags_ms = m4_lag["lag_times_ms"]
    tau_ms = float(m4_dec["tau_star_ms"][i_src, i_tgt])
    shift = int(m4_dec["tau_star_samples"][i_src, i_tgt])
    auc_zero = float(m4_dec["auc_zero"][i_src, i_tgt])
    auc_peak = float(m4_dec["auc_peak"][i_src, i_tgt])
    lag_gain = float(m4_dec["lag_gain"][i_src, i_tgt])
    dla = float(m4_dec["dla"][i_src, i_tgt])

    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1), facecolor="white")

    # Panel A：正反向滞后调谐曲线 + 95% 置换零分布带
    ax = axes[0]
    ax.fill_between(
        lags_ms,
        m4_perm["null_ci95_low"][i_src, i_tgt],
        m4_perm["null_ci95_high"][i_src, i_tgt],
        color="#cbd5e1", alpha=0.65, label="95% 置换零分布带",
    )
    ax.plot(lags_ms, m4_lag["lag_gal"][i_src, i_tgt], color="#c2410c", lw=2.3, label=f"正向 {src_name} → {tgt_name}")
    ax.plot(lags_ms, m4_lag["lag_gal"][i_tgt, i_src], color="#1d4e89", lw=2.0, ls="--", label=f"反向 {tgt_name} → {src_name}")
    ax.axhline(0.5, color="#334155", lw=1.0, ls=":")
    ax.axvline(0.0, color="#64748b", lw=1.2, ls="--", label="Δτ = 0 ms（原版）")
    ax.axvline(tau_ms, color="#c2410c", lw=1.4, ls="-.", label=f"τ* = {tau_ms:+.1f} ms")
    ax.scatter([0.0], [auc_zero], color="#2563eb", s=60, zorder=5)
    ax.scatter([tau_ms], [auc_peak], color="#c2410c", s=72, zorder=5)
    ax.text(
        0.03, 0.96,
        f"边：{src_name} → {tgt_name} (d={dist_cm[i_src, i_tgt]:.1f} cm)\n"
        f"AUC(0ms)={auc_zero:.3f} → AUC(τ*)={auc_peak:.3f}\n"
        f"Δ_lag={lag_gain:+.3f}, DLA={dla:+.3f}\n"
        f"q_peak={m4_dec['q_peak'][i_src, i_tgt]:.2e}, q_lag={m4_dec['q_lag'][i_src, i_tgt]:.2e}",
        transform=ax.transAxes, va="top", fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffdf9", edgecolor="#cbd5e1"),
    )
    ax.set_ylim(0.10, 1.02)
    ax.set_xlabel("时间滞后 Δτ (ms)")
    ax.set_ylabel("5 折交叉验证 ROC-AUC")
    ax.set_title("A. 正/反向滞后调谐曲线与置换零分布带", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # Panel B：双电极 Haufe 前向时间激活模式滞后对齐
    ax2 = axes[1]
    t_win_ms = m4_lag["window_times_s"] * 1000.0
    a_src = m4_lag["haufe_patterns"][i_src]
    a_tgt = m4_lag["haufe_patterns"][i_tgt]
    a_src_n = a_src / (np.max(np.abs(a_src)) + 1e-12)
    a_tgt_n = a_tgt / (np.max(np.abs(a_tgt)) + 1e-12)
    # 若峰值反极性，用符号提示但保持真实极性不篡改
    a_tgt_shift = np.full_like(a_tgt_n, np.nan)
    if shift > 0:
        a_tgt_shift[:-shift] = a_tgt_n[shift:]
    elif shift < 0:
        a_tgt_shift[-shift:] = a_tgt_n[:shift]
    else:
        a_tgt_shift[:] = a_tgt_n

    valid = np.isfinite(a_tgt_shift)
    r_zero = float(np.corrcoef(a_src_n, a_tgt_n)[0, 1])
    r_align = float(np.corrcoef(a_src_n[valid], a_tgt_shift[valid])[0, 1]) if np.sum(valid) > 4 else float("nan")

    ax2.plot(t_win_ms, a_src_n, color="#0f172a", lw=2.3, label=f"源 {src_name} Haufe 模式 a(t)")
    ax2.plot(t_win_ms, a_tgt_n, color="#2563eb", lw=1.6, ls=":", label=f"目标 {tgt_name} 未对齐 (r={r_zero:+.2f})")
    ax2.plot(
        t_win_ms, a_tgt_shift, color="#c2410c", lw=2.2, ls="--",
        label=f"目标 {tgt_name} 平移 τ* (r={r_align:+.2f})",
    )
    ax2.axhline(0.0, color="#94a3b8", lw=0.8)
    ax2.set_xlabel("核心特征窗时间 t (ms)")
    ax2.set_ylabel("归一化 Haufe 前向激活模式（无量纲）")
    ax2.set_title("B. 双电极 Haufe 前向模式滞后对齐", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(alpha=0.25)

    # Panel C：条件差异 CSD 波形对齐（µV/m²）与双端 Lag-TimeGAL 动态耦合条带
    ax3 = axes[2]
    s0, s1 = m4_lag["window_start_idx"], m4_lag["window_end_idx"]
    # 单位换算：V/m² -> µV/m² (× 1e6)
    diff_src = erp_diff_csd[i_src, s0:s1] * 1e6
    diff_tgt_zero = erp_diff_csd[i_tgt, s0:s1] * 1e6
    diff_tgt_align = erp_diff_csd[i_tgt, s0 + shift : s1 + shift] * 1e6

    ax3.plot(t_win_ms, diff_src, color="#0f172a", lw=2.2, label=f"源 {src_name} 差异波 (Face - Scrambled)")
    ax3.plot(t_win_ms, diff_tgt_zero, color="#2563eb", lw=1.5, ls=":", label=f"目标 {tgt_name} 未对齐差异波")
    ax3.plot(t_win_ms, diff_tgt_align, color="#c2410c", lw=2.1, ls="--", label=f"目标 {tgt_name} 平移 {tau_ms:+.1f} ms")
    ax3.axhline(0.0, color="#94a3b8", lw=0.8)
    ax3.set_xlabel("核心特征窗时间 t (ms)")
    ax3.set_ylabel("CSD 条件差异波幅度 (µV/m²)")

    # 副轴叠加双端 Lag-TimeGAL(i -> j, t) 耦合强度包络
    ax3_r = ax3.twinx()
    bi_curve = m4_bi["lag_timegal"][i_src, i_tgt]
    ax3_r.fill_between(
        t_win_ms, 0.0, np.abs(bi_curve), color="#f59e0b", alpha=0.22,
        label="|Lag-TimeGAL(t)| 耦合包络",
    )
    ax3_r.set_ylabel("|Lag-TimeGAL(t)| 双端耦合强度", color="#b45309")
    ax3_r.tick_params(axis="y", colors="#b45309")
    ax3_r.set_ylim(0.0, max(0.15, float(np.max(np.abs(bi_curve))) * 2.2))
    ax3.set_title("C. CSD 差异波滞后对齐与双端耦合时程", fontweight="bold")
    lines1, labels1 = ax3.get_legend_handles_labels()
    lines2, labels2 = ax3_r.get_legend_handles_labels()
    ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.6, frameon=True, facecolor="white")
    ax3.grid(alpha=0.25)

    fig.suptitle(
        f"典型显著边下钻机理诊断：{src_name} → {tgt_name}（筛选类型：{reason}，M5 CSD + EOG-ICA 主轨）",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "03-example-edge-lag-tuning-and-haufe-alignment.png")


def _plot_fig4_ablation_summary(out_dir: Path, ablation_rows: list[dict]) -> None:
    """图 4：M0–M5 消融实验综合对比图（解码效应、距离压制、平滑度与显著边、计算耗时）。"""
    ids = [r["model_id"] for r in ablation_rows]
    x = np.arange(len(ids))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), facecolor="white")

    # (A) 单电极 vs 跨电极绝对效应
    ax = axes[0, 0]
    within = [r["within_sensor_auc_mean"] for r in ablation_rows]
    off_abs = [r["offdiag_abs_eff_mean"] for r in ablation_rows]
    off_p95 = [r["offdiag_abs_eff_p95"] for r in ablation_rows]
    ax.plot(x, within, "-o", color="#0f172a", lw=2.2, markersize=6.5, label="单电极平均 AUC (对角线)")
    ax.set_ylabel("单电极解码 AUC", color="#0f172a")
    ax.set_ylim(0.50, max(0.85, max(within) + 0.05))
    ax_r = ax.twinx()
    ax_r.bar(x - 0.16, off_abs, width=0.30, color="#64748b", alpha=0.80, label="跨电极均值 |AUC-0.5|")
    ax_r.bar(x + 0.16, off_p95, width=0.30, color="#c2410c", alpha=0.85, label="跨电极 P95 |AUC-0.5|")
    ax_r.set_ylabel("跨电极绝对效应 |AUC - 0.5|", color="#9a3412")
    ax_r.set_ylim(0.0, max(0.35, max(off_p95) * 1.25))
    ax.set_xticks(x)
    ax.set_xticklabels(ids, fontweight="bold")
    ax.set_title("A. M0→M5 逐项消融：单电极解码与跨电极泛化强度", fontweight="bold")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax_r.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)

    # (B) 短距离 (<6 cm) 容积传导压制 vs 远距离 (>=10 cm) 跨区效应
    ax2 = axes[0, 1]
    short_e = [r["short_lt6cm_abs_eff"] for r in ablation_rows]
    long_e = [r["long_ge10cm_abs_eff"] for r in ablation_rows]
    ratio = [r["long_to_short_ratio"] for r in ablation_rows]
    w = 0.34
    ax2.bar(x - w / 2, short_e, width=w, color="#ef4444", alpha=0.80, label="短距离 (< 6 cm) 均值 |AUC-0.5|")
    ax2.bar(x + w / 2, long_e, width=w, color="#0284c7", alpha=0.85, label="远距离 (≥ 10 cm) 均值 |AUC-0.5|")
    ax2.set_ylim(0.0, max(short_e) * 1.38)
    ax2_r = ax2.twinx()
    ax2_r.plot(x, ratio, "-D", color="#0f766e", lw=2.2, markersize=6, label="远/近距离效应比值")
    ax2_r.set_ylabel("远/近距离比值", color="#0f766e")
    ax2_r.set_ylim(min(ratio) * 0.85, max(ratio) * 1.12)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ids, fontweight="bold")
    ax2.set_ylabel("跨电极均值 |AUC - 0.5|")
    ax2.set_title("B. 短距离 (<6 cm) 与远距离 (≥10 cm) 跨电极效应对比", fontweight="bold")
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2_r.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(axis="y", alpha=0.25)

    # (C) 解码器时间权重粗糙度 + 边检出数
    ax3 = axes[1, 0]
    rough = [r["weight_roughness_mean"] for r in ablation_rows]
    edges = [r["n_selected_edges"] for r in ablation_rows]
    bars = ax3.bar(x - 0.16, rough, width=0.32, color="#6366f1", alpha=0.85, label="权重二阶差分粗糙度 ||D2 w||/||w|| (越低越平滑)")
    for b in bars:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}", ha="center", fontsize=8.2)
    ax3_r = ax3.twinx()
    bars2 = ax3_r.bar(x + 0.16, edges, width=0.32, color="#f59e0b", alpha=0.82, label="筛选后显著/硬阈值边数")
    for b in bars2:
        ax3_r.text(b.get_x() + b.get_width() / 2, b.get_height() + 6, f"{int(b.get_height())}", ha="center", fontsize=8.2)
    ax3.set_xticks(x)
    ax3.set_xticklabels(ids, fontweight="bold")
    ax3.set_ylabel("权重时间粗糙度（无量纲）", color="#4338ca")
    ax3_r.set_ylabel("显著/阈值筛选边数", color="#b45309")
    ax3.set_ylim(0.0, max(rough) * 1.28)
    ax3_r.set_ylim(0.0, max(max(edges), 50) * 1.25)
    ax3.set_title("C. 时间平滑正则效果与硬阈值/FDR 筛选边数对比", fontweight="bold")
    l1, lb1 = ax3.get_legend_handles_labels()
    l2, lb2 = ax3_r.get_legend_handles_labels()
    ax3.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.9, frameon=True, facecolor="white")
    ax3.grid(axis="y", alpha=0.25)

    # (D) 计算耗时对比（对数坐标：朴素重训外推 vs 闭式矩阵投影置换）
    ax4 = axes[1, 1]
    fit_t = [r["fit_elapsed_s"] for r in ablation_rows]
    perm_t = [r["perm_elapsed_s"] if r["perm_elapsed_s"] is not None else 0.0 for r in ablation_rows]
    perm_labels = [
        "M0 零滞后拟合",
        "M1 零滞后拟合",
        "M2 平滑岭拟合",
        "M3 全滞后拟合",
        "M4 闭式1000置换\n(实测)",
        "M0 朴素1000置换\n(零滞后外推)",
        "M3 朴素1000置换\n(全滞后外推)",
    ]
    # M3 全滞后朴素置换外推 ≈ M3_fit_s * 1000
    m0_est = ablation_rows[0]["perm_elapsed_s"]
    m3_est = ablation_rows[3]["fit_elapsed_s"] * float(N170_PARAMS["n_permutations"])
    m4_real = ablation_rows[4]["perm_elapsed_s"]
    vals_t = [fit_t[0], fit_t[1], fit_t[2], fit_t[3], m4_real, m0_est, m3_est]
    colors_t = ["#64748b", "#64748b", "#0f766e", "#0284c7", "#16a34a", "#f97316", "#dc2626"]
    xt = np.arange(len(perm_labels))
    bt = ax4.bar(xt, vals_t, color=colors_t, alpha=0.88)
    ax4.set_yscale("log")
    ax4.set_ylim(0.1, max(vals_t) * 4.5)
    for bar, v in zip(bt, vals_t):
        lbl = f"{v:.1f}s" if v < 120 else f"{v/60.0:.1f}m"
        ax4.text(bar.get_x() + bar.get_width() / 2, v * 1.18, lbl, ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax4.set_xticks(xt)
    ax4.set_xticklabels(perm_labels, rotation=24, ha="right", fontsize=7.8)
    ax4.set_ylabel("计算耗时（秒，对数刻度）")
    ax4.set_title(
        f"D. 计算效率对比（闭式投影加速 ≈ {m3_est / max(m4_real, 1e-6):.0f}×）",
        fontweight="bold",
    )
    ax4.grid(axis="y", which="both", alpha=0.25)

    fig.suptitle(
        "ERP-CORE N170 (sub-001)：M0–M5 逐项消融综合性能与计算效率对比",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "04-ablation-pareto-summary.png")


def _plot_fig5_ica_bidir_debiased(
    out_dir: Path,
    ch_names: list[str],
    dist_cm: np.ndarray,
    ica_summary: dict,
    baseline_vc: dict,
    m4_dec: dict,
    m4b_dec: dict,
    m5_dec: dict,
    m2_debiased_mean: float,
    m4_raw_mean: float,
    m4_deb_mean: float,
    m5_raw_mean: float,
    m5_deb_mean: float,
) -> None:
    """图 5：M4 + EOG-ICA 去眼动 + 去偏效应量 + 双向一致性门控四联专项诊断图。"""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.8), facecolor="white")

    # (A) 20 个 FastICA 成分与双极 EOG 的相关性 |r|
    ax = axes[0, 0]
    veog = np.abs(np.asarray(ica_summary["veog_bipolar_scores"], dtype=np.float64))
    heog = np.abs(np.asarray(ica_summary["heog_bipolar_scores"], dtype=np.float64))
    ic_idx = np.arange(len(veog))
    w = 0.38
    ax.bar(ic_idx - w / 2, veog, width=w, color="#dc2626", alpha=0.85, label="|r| with VEOG_bipolar (FP2 - VEOG)")
    ax.bar(ic_idx + w / 2, heog, width=w, color="#1d4e89", alpha=0.85, label="|r| with HEOG_bipolar (HEOG_L - HEOG_R)")
    thresh = float(ica_summary["eog_corr_threshold"])
    ax.axhline(thresh, color="#0f172a", lw=1.3, ls="--", label=f"自动剔除阈值 |r| = {thresh:.2f}")
    for ex_ic in ica_summary["excluded_ics"]:
        peak_r = max(veog[ex_ic], heog[ex_ic])
        ax.text(
            ex_ic, peak_r + 0.03, f"剔除\nIC{ex_ic}", ha="center", va="bottom",
            fontsize=8.2, fontweight="bold", color="#991b1b",
        )
    ax.set_xticks(ic_idx)
    ax.set_xticklabels([f"{i}" for i in ic_idx], fontsize=8)
    ax.set_ylim(0.0, 1.12)
    ax.set_xlabel("FastICA 独立成分编号 (n_components = 20)")
    ax.set_ylabel("与双极眼电导联的绝对相关 |r|")
    ax.set_title(
        f"A. 双极 EOG 自动 ICA 眼动检测（前额 RMS 下降 {ica_summary['frontal_rms_reduction_ratio']:.1%}）",
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax.grid(axis="y", alpha=0.25)

    # (B) 刺激前无任务基线 [-200, 0] ms 自发空间相关 |r| 随距离衰减（纯净衡量容积传导去混叠）
    ax2 = axes[0, 1]
    bin_edges = np.array([0.0, 4.5, 6.0, 8.0, 10.5, 13.5, 17.0, 24.0])
    prof_avg = _compute_distance_profile(baseline_vc["avgref"]["abs_corr_matrix"], dist_cm, bin_edges)
    prof_csd = _compute_distance_profile(baseline_vc["csd"]["abs_corr_matrix"], dist_cm, bin_edges)
    prof_ica_csd = _compute_distance_profile(baseline_vc["csd_ica"]["abs_corr_matrix"], dist_cm, bin_edges)
    ax2.axvspan(0.0, 6.0, color="#fee2e2", alpha=0.45, label="短距离 (< 6 cm)")
    for prof, color, ls, mk, lbl in (
        (prof_avg, "#475569", "-", "o", f"AvgRef 基线 (<6cm |r|={baseline_vc['avgref']['short_lt6cm_abs_r']:.3f})"),
        (prof_csd, "#0284c7", "--", "s", f"CSD 无ICA (<6cm |r|={baseline_vc['csd']['short_lt6cm_abs_r']:.3f})"),
        (prof_ica_csd, "#c2410c", "-", "D", f"CSD + ICA (<6cm |r|={baseline_vc['csd_ica']['short_lt6cm_abs_r']:.3f})"),
    ):
        cx = np.array(prof["bin_centers_cm"])
        ax2.plot(cx, prof["mean_abs_eff"], color=color, ls=ls, marker=mk, lw=2.2, markersize=5.5, label=lbl)
        ax2.fill_between(cx, prof["q25"], prof["q75"], color=color, alpha=0.14)
    ax2.axvline(6.0, color="#dc2626", lw=1.1, ls=":")
    ax2.set_xlim(2.0, 22.0)
    ax2.set_ylim(0.0, 0.92)
    ax2.set_xlabel("电极间 3D 球面测地距离 (cm)")
    ax2.set_ylabel("刺激前 [-200, 0] ms 跨电极自发相关 |r|")
    ax2.set_title("B. 无任务基线窗空间相关衰减（独立验证 CSD 容积传导压制）", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")
    ax2.grid(alpha=0.25)

    # (C) 原始效应 |E| vs 去偏效应 |E| - E[|E|_null]（消除 31 档滞后极值上偏）
    ax3 = axes[1, 0]
    m2_raw = float(np.mean(m4_dec["abs_eff_zero"][~np.eye(len(ch_names), dtype=bool)]))
    cats_c = ["M2\n(CSD 零滞后)", "M4 / M4b\n(CSD 31滞后)", "M5\n(CSD+ICA 31滞后)"]
    raw_vals = [m2_raw, m4_raw_mean, m5_raw_mean]
    deb_vals = [m2_debiased_mean, m4_deb_mean, m5_deb_mean]
    xc = np.arange(len(cats_c))
    b1 = ax3.bar(xc - 0.17, raw_vals, width=0.32, color="#94a3b8", label="原始均值 |AUC - 0.5|（含极值偏置）")
    b2 = ax3.bar(xc + 0.17, deb_vals, width=0.32, color="#0f766e", label="去偏均值 |AUC - 0.5| - E[|E|_null]")
    for bars in (b1, b2):
        for b in bars:
            ax3.text(
                b.get_x() + b.get_width() / 2, b.get_height() + 0.004, f"{b.get_height():.3f}",
                ha="center", va="bottom", fontsize=8.6, fontweight="bold",
            )
    ax3.set_ylim(0.0, max(raw_vals) * 1.28)
    ax3.set_xticks(xc)
    ax3.set_xticklabels(cats_c, fontsize=9)
    ax3.set_ylabel("全脑非对角平均跨电极效应")
    ax3.set_title("C. 去偏效应量消除多滞后极值上偏对比", fontweight="bold")
    ax3.legend(loc="upper left", fontsize=8.2, frameon=True, facecolor="white")
    ax3.grid(axis="y", alpha=0.25)

    # (D) 有向延迟边结构变化：M4 (单向无ICA) -> M4b (双向无ICA) -> M5 (双向+ICA)
    ax4 = axes[1, 1]
    is_frontal = np.array([c.upper().startswith(("FP", "F")) for c in ch_names], dtype=bool)

    def _edge_breakdown(dec_obj: dict) -> tuple[int, int, int, int]:
        m_dir = dec_obj["mask_directed_forward"]
        n_pos = int(dec_obj["mask_directed_positive"].sum())
        n_neg = int(dec_obj["mask_directed_negative"].sum())
        src_i, _ = np.where(m_dir)
        n_front = int(np.sum(is_frontal[src_i]))
        n_nonfront = int(len(src_i) - n_front)
        return n_pos, n_neg, n_front, n_nonfront

    stats_d = [_edge_breakdown(m4_dec), _edge_breakdown(m4b_dec), _edge_breakdown(m5_dec)]
    stages = ["M4\n(无ICA 单向门控)", "M4b\n(无ICA 双向门控)", "M5\n(ICA + 双向门控)"]
    xd = np.arange(len(stages))
    pos_cnt = [s[0] for s in stats_d]
    neg_cnt = [s[1] for s in stats_d]
    front_cnt = [s[2] for s in stats_d]
    nonf_cnt = [s[3] for s in stats_d]

    w4 = 0.28
    ax4.bar(xd - w4 / 2 - 0.02, pos_cnt, width=w4, color="#ea580c", label="同极性正向延迟边 (AUC > 0.5)")
    ax4.bar(xd - w4 / 2 - 0.02, neg_cnt, bottom=pos_cnt, width=w4, color="#3b82f6", label="反极性延迟边 (AUC < 0.5)")
    ax4.bar(xd + w4 / 2 + 0.02, front_cnt, width=w4, color="#a855f7", alpha=0.85, label="额区起点边 (FP/F/FC → *)")
    ax4.bar(xd + w4 / 2 + 0.02, nonf_cnt, bottom=front_cnt, width=w4, color="#14b8a6", alpha=0.85, label="中后区起点边 (C/P/PO/O → *)")
    for idx_s in range(len(stages)):
        tot = pos_cnt[idx_s] + neg_cnt[idx_s]
        ax4.text(xd[idx_s] - w4 / 2 - 0.02, tot + 0.4, f"正{pos_cnt[idx_s]}/反{neg_cnt[idx_s]}", ha="center", fontsize=8.0, fontweight="bold")
        ax4.text(xd[idx_s] + w4 / 2 + 0.02, tot + 0.4, f"额{front_cnt[idx_s]}/后{nonf_cnt[idx_s]}", ha="center", fontsize=8.0, fontweight="bold")
    ax4.set_ylim(0.0, max(10, max(pos_cnt[i] + neg_cnt[i] for i in range(3)) + 5.5))
    ax4.set_xticks(xd)
    ax4.set_xticklabels(stages, fontsize=9)
    ax4.set_ylabel("FDR 显著有向延迟边数")
    ax4.set_title("D. 双向门控与 EOG-ICA 对有向边极性/脑区结构的影响", fontweight="bold")
    ax4.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white")
    ax4.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "ERP-CORE N170 (sub-001)：M4 → M4b (去偏/双向门控) → M5 (+ EOG-ICA 去眼动) 机制诊断",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "05-ica-eog-and-bidir-debiased-impact.png")


def _build_track_web_payload(
    track_name: str,
    unit_label: str,
    ch_names: list[str],
    order: np.ndarray,
    lag_res: dict,
    perm_res: dict,
    dec: dict,
    bi: dict,
    erp_diff_full: np.ndarray,
    full_times_s: np.ndarray,
    scale_to_display: float = 1e6,
) -> dict:
    """将单个空间滤波轨（CSD 或 AvgRef）打包为紧凑的四联交互看板 JSON 结构。"""
    n_ch = len(ch_names)
    s0, s1 = int(lag_res["window_start_idx"]), int(lag_res["window_end_idx"])
    max_shift = int(np.max(np.abs(lag_res["lag_samples"])))
    ext_s0 = s0 - max_shift
    ext_s1 = s1 + max_shift

    def _r(arr: np.ndarray, digits: int = 4) -> list:
        return np.round(arr, digits).tolist()

    # 稀疏导出显著边列表及对应 50–250 ms Lag-TimeGAL 时程（大幅压缩 JSON 体积）
    sig_edges = []
    for i in range(n_ch):
        for j in range(n_ch):
            if i == j:
                continue
            if not dec["mask_peak"][i, j]:
                continue
            sig_edges.append(
                {
                    "src": int(i),
                    "tgt": int(j),
                    "src_name": ch_names[i],
                    "tgt_name": ch_names[j],
                    "category": str(dec["edge_category"][i, j]),
                    "bidir_consistent": bool(dec["mask_directed_bidir"][i, j]),
                    "polarity": "positive" if dec["eff_peak"][i, j] >= 0.0 else "negative",
                    "polarity_corrected": bool(dec["mask_polarity_corrected"][i, j]),
                    "auc_zero": round(float(dec["auc_zero"][i, j]), 4),
                    "auc_peak": round(float(dec["auc_peak"][i, j]), 4),
                    "eff_zero": round(float(dec["eff_zero"][i, j]), 4),
                    "eff_peak": round(float(dec["eff_peak"][i, j]), 4),
                    "debiased_abs_eff_peak": (
                        None
                        if dec["debiased_abs_eff_peak"] is None
                        else round(float(dec["debiased_abs_eff_peak"][i, j]), 4)
                    ),
                    "tau_star_ms": round(float(dec["tau_star_ms"][i, j]), 3),
                    "tau_star_samples": int(dec["tau_star_samples"][i, j]),
                    "rev_tau_star_ms": round(float(dec["tau_star_ms"][j, i]), 3),
                    "lag_gain": round(float(dec["lag_gain"][i, j]), 4),
                    "dla": round(float(dec["dla"][i, j]), 4),
                    "q_peak": float(f"{dec['q_peak'][i, j]:.3e}"),
                    "q_lag": (
                        None
                        if not np.isfinite(dec["q_lag"][i, j])
                        else float(f"{dec['q_lag'][i, j]:.3e}")
                    ),
                    "timegal_series": _r(bi["lag_timegal"][i, j], 4),
                }
            )
    sig_edges.sort(key=lambda e: abs(e["eff_peak"]), reverse=True)

    # 归一化 Haufe 模式用于前端波形直接对比
    haufe = lag_res["haufe_patterns"]
    haufe_disp = haufe / (np.max(np.abs(haufe), axis=1, keepdims=True) + 1e-12)

    deb_signed = (
        np.where(dec["mask_peak"], dec["debiased_eff_peak_signed"], 0.0)
        if dec["debiased_eff_peak_signed"] is not None
        else np.where(dec["mask_peak"], dec["eff_peak"], 0.0)
    )

    return {
        "track": track_name,
        "unit": unit_label,
        "diag_auc": _r(dec["diag_auc"], 4),
        "node_net_dla": _r(dec["node_net_dla"], 4),
        "auc_zero": _r(dec["auc_zero"], 4),
        "auc_peak": _r(dec["auc_peak"], 4),
        "eff_zero": _r(dec["eff_zero"], 4),
        "eff_peak_sig": _r(np.where(dec["mask_peak"], dec["eff_peak"], 0.0), 4),
        "debiased_eff_peak_sig": _r(deb_signed, 4),
        "tau_star_ms": _r(dec["tau_star_ms"], 3),
        "tau_star_samples": dec["tau_star_samples"].astype(int).tolist(),
        "lag_gain": _r(dec["lag_gain"], 4),
        "dla": _r(dec["dla"], 4),
        "mask_peak": dec["mask_peak"].astype(int).tolist(),
        "mask_lag": dec["mask_lag"].astype(int).tolist(),
        "mask_directed_forward": dec["mask_directed_forward"].astype(int).tolist(),
        "mask_directed_bidir": dec["mask_directed_bidir"].astype(int).tolist(),
        "mask_directed_positive": dec["mask_directed_positive"].astype(int).tolist(),
        "mask_directed_negative": dec["mask_directed_negative"].astype(int).tolist(),
        "mask_zero_lag_shared": dec["mask_zero_lag_shared"].astype(int).tolist(),
        "mask_polarity_corrected": dec["mask_polarity_corrected"].astype(int).tolist(),
        "q_peak": [
            [None if not np.isfinite(v) else float(f"{v:.3e}") for v in row]
            for row in dec["q_peak"]
        ],
        "q_lag": [
            [None if not np.isfinite(v) else float(f"{v:.3e}") for v in row]
            for row in dec["q_lag"]
        ],
        "lag_gal": _r(lag_res["lag_gal"], 4),
        "null_ci95_low": _r(perm_res["null_ci95_low"], 4),
        "null_ci95_high": _r(perm_res["null_ci95_high"], 4),
        "haufe_patterns_signed": _r(haufe_disp, 4),
        "haufe_patterns_norm": _r(bi["haufe_patterns_norm"], 4),
        "erp_diff_ext": _r(erp_diff_full[:, ext_s0:ext_s1] * scale_to_display, 3),
        "ext_times_ms": _r(full_times_s[ext_s0:ext_s1] * 1000.0, 2),
        "ext_window_offset": int(max_shift),
        "sig_edges": sig_edges,
        "counts": {
            "fdr_peak": int(dec["mask_peak"].sum()),
            "fdr_zero": int(dec["mask_zero"].sum()),
            "directed_forward": int(dec["mask_directed_forward"].sum()),
            "directed_bidir": int(dec["mask_directed_bidir"].sum()),
            "directed_positive": int(dec["mask_directed_positive"].sum()),
            "directed_negative": int(dec["mask_directed_negative"].sum()),
            "zero_lag_shared": int(dec["mask_zero_lag_shared"].sum()),
            "broad_shared": int(dec["mask_broad_shared"].sum()),
            "polarity_corrected": int(dec["mask_polarity_corrected"].sum()),
        },
    }


def run_n170_ablation(
    download: bool = False,
    output_dir: Path | None = None,
    n_permutations: int = N170_PARAMS["n_permutations"],
    seed: int = N170_PARAMS["seed"],
) -> dict:
    """运行真实 ERP-CORE N170 sub-001 完整 M0–M5 消融实验并导出静态图与 Web 数据包。"""
    out_dir = output_dir or (ROOT / "figures" / "lag-timegal-n170")
    out_dir.mkdir(parents=True, exist_ok=True)
    has_cjk_font = core.configure_chinese_font()

    print("=== 阶段二：ERP-CORE N170 (sub-001) M0–M5 消融实验 ===")
    print(
        f"Env: Python {platform.python_version()} | MNE {mne.__version__} | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | sklearn {sklearn.__version__} | "
        f"NotoCJK={has_cjk_font}"
    )

    data_dir = locate_or_download_n170(download=download)
    loaded = load_n170_dual_tracks(data_dir)
    ep_avg = loaded["epochs_avg_256"]
    ep_csd = loaded["epochs_csd_256"]
    ep_ica_avg = loaded["epochs_ica_avg_256"]
    ep_ica_csd = loaded["epochs_ica_csd_256"]
    ica_summary = loaded["ica_summary"]
    y = loaded["y"]
    ch_names = loaded["ch_names"]
    info = loaded["info"]

    print(
        f"Dataset: ERP-CORE N170 sub-001 | 256 Hz X shape={ep_avg.get_data().shape} "
        f"(AvgRef unit: V, CSD unit: V/m², coord: head) | "
        f"face={int(y.sum())}, scrambled_face={int((y==0).sum())} | "
        f"EOG-ICA excluded={ica_summary['excluded_ics']} "
        f"(frontal RMS {ica_summary['frontal_rms_before_uV']:.1f} -> "
        f"{ica_summary['frontal_rms_after_uV']:.1f} µV, "
        f"-{ica_summary['frontal_rms_reduction_ratio']:.1%})"
    )

    dist_cm, xyz_m = core.compute_geodesic_distance_matrix(info)
    pos2d = core.compute_sensor_2d_positions(info)
    order, ordered_names, lobe_groups = core.sort_channels_anatomically(ch_names, info)

    # 刺激前无任务基线 [-200, 0] ms 自发空间相关（纯净衡量容积传导去混叠）
    baseline_vc = {
        "avgref": core.compute_baseline_spatial_correlation(ep_avg, dist_cm),
        "csd": core.compute_baseline_spatial_correlation(ep_csd, dist_cm),
        "avgref_ica": core.compute_baseline_spatial_correlation(ep_ica_avg, dist_cm),
        "csd_ica": core.compute_baseline_spatial_correlation(ep_ica_csd, dist_cm),
    }
    print(
        f"[Pre-stimulus Baseline [-200,0]ms <6cm |r|] "
        f"AvgRef={baseline_vc['avgref']['short_lt6cm_abs_r']:.3f} -> "
        f"CSD={baseline_vc['csd']['short_lt6cm_abs_r']:.3f} -> "
        f"CSD+ICA={baseline_vc['csd_ica']['short_lt6cm_abs_r']:.3f}"
    )

    # 全部消融模型共享完全一致的 5 折分层交叉验证划分
    cv = StratifiedKFold(n_splits=N170_PARAMS["cv_splits"], shuffle=True, random_state=seed)
    splits = list(cv.split(np.zeros(len(y)), y))

    # 校验 1024 Hz 与 256 Hz 重采样一致性（在 M0 AvgRef 零滞后矩阵上做直接对比）
    m0_1024 = run_official_zero_lag_baseline(
        loaded["epochs_avg_1024"], y, splits, seed=seed, benchmark_perm_trials=1
    )
    m0_256 = run_official_zero_lag_baseline(
        ep_avg, y, splits, seed=seed, benchmark_perm_trials=5
    )
    off = ~np.eye(len(ch_names), dtype=bool)
    resample_corr = float(
        np.corrcoef(m0_1024["auc_matrix"][off], m0_256["auc_matrix"][off])[0, 1]
    )
    resample_mad = float(
        np.mean(np.abs(m0_1024["auc_matrix"][off] - m0_256["auc_matrix"][off]))
    )
    resample_diag_mad = float(
        np.mean(np.abs(np.diag(m0_1024["auc_matrix"]) - np.diag(m0_256["auc_matrix"])))
    )
    print(
        f"[Resampling Consistency 1024Hz vs 256Hz] off-diag r={resample_corr:.4f}, "
        f"off-diag MAD={resample_mad:.4f}, diag MAD={resample_diag_mad:.4f}"
    )

    # M1: M0 + CSD 表面拉普拉斯
    m1_256 = run_official_zero_lag_baseline(
        ep_csd, y, splits, seed=seed, benchmark_perm_trials=5
    )

    # M2: M1 + TemporalSmoothRidge + WithinSensorScaler (仅零滞后)
    t_m2 = time.perf_counter()
    m2_res = core.compute_lag_gal(
        ep_csd, y, window=tuple(N170_PARAMS["window_s"]),
        lag_samples=np.array([0], dtype=int), cv=splits,
        random_state=seed, return_fold_artifacts=False,
    )
    m2_fit_s = time.perf_counter() - t_m2
    m2_auc = m2_res["lag_gal"][:, :, 0]

    # M3: M2 + Lag-GAL (完整滞后张量，未加 FDR 门控)
    t_m3 = time.perf_counter()
    m3_res = core.compute_lag_gal(
        ep_csd, y, window=tuple(N170_PARAMS["window_s"]),
        max_lag_ms=N170_PARAMS["max_lag_ms"], cv=splits,
        random_state=seed, return_fold_artifacts=True,
    )
    m3_fit_s = time.perf_counter() - t_m3
    m3_dec_ungated = core.decompose_lag_metrics(
        m3_res["lag_gal"], m3_res["lag_times_ms"], lag_samples=m3_res["lag_samples"],
        p_peak=None, p_lag=None, p_zero=None, delta0_ms=N170_PARAMS["delta0_ms"],
    )

    # M4 (完整原方案): M3 + 闭式快速并行置换 (B=1000) + MNE FDR 门控（单向有向门控）+ 双端 Haufe
    m4_perm = core.fast_permutation_lag_gal(
        m3_res, y, n_permutations=n_permutations, random_state=seed
    )
    m4_dec = core.decompose_lag_metrics(
        m3_res["lag_gal"], m3_res["lag_times_ms"], lag_samples=m3_res["lag_samples"],
        p_peak=m4_perm["p_peak"], p_lag=m4_perm["p_lag"], p_zero=m4_perm["p_zero"],
        delta0_ms=N170_PARAMS["delta0_ms"], alpha=N170_PARAMS["fdr_alpha"], fdr_method="indep",
        null_peak_mean=m4_perm["null_peak_mean"],
        null_zero_mean=m4_perm["null_zero_mean"],
        null_lag_gain_mean=m4_perm["null_lag_gain_mean"],
        bidir_tol_ms=N170_PARAMS["bidir_tol_ms"],
        require_bidirectional=False,
    )
    m4_bi = core.compute_haufe_bi_timegal(
        m3_res["lag_gal"], m4_dec["tau_star_samples"], m4_dec["mask_peak"],
        m3_res["haufe_patterns"], best_lag_idx=m4_dec["best_lag_idx"],
    )

    # M4b (纯统计改进对照): M4 + 去偏效应量 + 严格双向一致性门控（无 ICA）
    m4b_dec = core.decompose_lag_metrics(
        m3_res["lag_gal"], m3_res["lag_times_ms"], lag_samples=m3_res["lag_samples"],
        p_peak=m4_perm["p_peak"], p_lag=m4_perm["p_lag"], p_zero=m4_perm["p_zero"],
        delta0_ms=N170_PARAMS["delta0_ms"], alpha=N170_PARAMS["fdr_alpha"], fdr_method="indep",
        null_peak_mean=m4_perm["null_peak_mean"],
        null_zero_mean=m4_perm["null_zero_mean"],
        null_lag_gain_mean=m4_perm["null_lag_gain_mean"],
        bidir_tol_ms=N170_PARAMS["bidir_tol_ms"],
        require_bidirectional=True,
    )

    # M5 (升级完整方案): M4 + 双极 EOG 引导 ICA 去眼动 + 去偏效应量 + 严格双向一致性门控
    t_m5 = time.perf_counter()
    m5_res = core.compute_lag_gal(
        ep_ica_csd, y, window=tuple(N170_PARAMS["window_s"]),
        max_lag_ms=N170_PARAMS["max_lag_ms"], cv=splits,
        random_state=seed, return_fold_artifacts=True,
    )
    m5_fit_s = time.perf_counter() - t_m5
    m5_perm = core.fast_permutation_lag_gal(
        m5_res, y, n_permutations=n_permutations, random_state=seed
    )
    m5_dec = core.decompose_lag_metrics(
        m5_res["lag_gal"], m5_res["lag_times_ms"], lag_samples=m5_res["lag_samples"],
        p_peak=m5_perm["p_peak"], p_lag=m5_perm["p_lag"], p_zero=m5_perm["p_zero"],
        delta0_ms=N170_PARAMS["delta0_ms"], alpha=N170_PARAMS["fdr_alpha"], fdr_method="indep",
        null_peak_mean=m5_perm["null_peak_mean"],
        null_zero_mean=m5_perm["null_zero_mean"],
        null_lag_gain_mean=m5_perm["null_lag_gain_mean"],
        bidir_tol_ms=N170_PARAMS["bidir_tol_ms"],
        require_bidirectional=True,
    )
    m5_bi = core.compute_haufe_bi_timegal(
        m5_res["lag_gal"], m5_dec["tau_star_samples"], m5_dec["mask_peak"],
        m5_res["haufe_patterns"], best_lag_idx=m5_dec["best_lag_idx"],
    )

    # 对照轨：在 AvgRef 上也运行完整 Lag-TimeGAL（带去偏与双向指标），以支持交互看板一键切换
    avg_lag_res = core.compute_lag_gal(
        ep_avg, y, window=tuple(N170_PARAMS["window_s"]),
        max_lag_ms=N170_PARAMS["max_lag_ms"], cv=splits,
        random_state=seed, return_fold_artifacts=True,
    )
    avg_perm = core.fast_permutation_lag_gal(
        avg_lag_res, y, n_permutations=n_permutations, random_state=seed
    )
    avg_dec = core.decompose_lag_metrics(
        avg_lag_res["lag_gal"], avg_lag_res["lag_times_ms"], lag_samples=avg_lag_res["lag_samples"],
        p_peak=avg_perm["p_peak"], p_lag=avg_perm["p_lag"], p_zero=avg_perm["p_zero"],
        delta0_ms=N170_PARAMS["delta0_ms"], alpha=N170_PARAMS["fdr_alpha"], fdr_method="indep",
        null_peak_mean=avg_perm["null_peak_mean"],
        null_zero_mean=avg_perm["null_zero_mean"],
        null_lag_gain_mean=avg_perm["null_lag_gain_mean"],
        bidir_tol_ms=N170_PARAMS["bidir_tol_ms"],
        require_bidirectional=False,
    )
    avg_bi = core.compute_haufe_bi_timegal(
        avg_lag_res["lag_gal"], avg_dec["tau_star_samples"], avg_dec["mask_peak"],
        avg_lag_res["haufe_patterns"], best_lag_idx=avg_dec["best_lag_idx"],
    )

    # 汇总 M0–M5 消融指标表（含 M4b 纯去偏/双向门控拆解）
    short_mask = off & (dist_cm < 6.0)
    m0_short_eff = float(np.mean(np.abs(m0_256["auc_matrix"] - 0.5)[short_mask]))

    ablation_rows = [
        _summarize_ablation_row(
            "M0",
            "官方基线 (AvgRef + StandardScaler + LR + 零滞后硬阈值)",
            m0_256["auc_matrix"],
            np.diag(m0_256["auc_matrix"]),
            dist_cm,
            m0_256["weight_roughness"],
            n_sig_edges=int(m0_256["hard_mask_01"].sum()),
            n_directed_edges=None,
            n_polarity_corrected=None,
            mean_lag_gain=0.0,
            bidir_consistency=None,
            fit_elapsed_s=m0_256["fit_elapsed_s"],
            perm_elapsed_s=m0_256["est_n_perm_zero_lag_s"],
            perm_time_note=f"基于 {m0_256['measured_perm_trials']} 次实测零滞后重训 ({m0_256['measured_perm_s']:.2f}s) 外推 {n_permutations} 次",
            m0_short_eff=m0_short_eff,
        ),
        _summarize_ablation_row(
            "M1",
            "M0 + CSD 表面拉普拉斯去混叠",
            m1_256["auc_matrix"],
            np.diag(m1_256["auc_matrix"]),
            dist_cm,
            m1_256["weight_roughness"],
            n_sig_edges=int(m1_256["hard_mask_01"].sum()),
            n_directed_edges=None,
            n_polarity_corrected=None,
            mean_lag_gain=0.0,
            bidir_consistency=None,
            fit_elapsed_s=m1_256["fit_elapsed_s"],
            perm_elapsed_s=m1_256["est_n_perm_zero_lag_s"],
            perm_time_note=f"基于 {m1_256['measured_perm_trials']} 次实测零滞后重训 ({m1_256['measured_perm_s']:.2f}s) 外推 {n_permutations} 次",
            m0_short_eff=m0_short_eff,
        ),
        _summarize_ablation_row(
            "M2",
            "M1 + TemporalSmoothRidge + WithinSensorScaler (零滞后)",
            m2_auc,
            np.diag(m2_auc),
            dist_cm,
            m2_res["weight_roughness"],
            n_sig_edges=int(np.sum((np.abs(m2_auc - 0.5) > 0.1) & off)),
            n_directed_edges=None,
            n_polarity_corrected=None,
            mean_lag_gain=0.0,
            bidir_consistency=None,
            fit_elapsed_s=m2_fit_s,
            perm_elapsed_s=None,
            perm_time_note="零滞后中间消融项（置换零均值取自 M4 零滞后切片）",
            m0_short_eff=m0_short_eff,
            debiased_abs_eff_mat=m4_dec["debiased_abs_eff_zero"],
        ),
        _summarize_ablation_row(
            "M3",
            "M2 + Lag-GAL 全滞后张量 (未加 FDR 门控)",
            m3_dec_ungated["auc_peak"],
            m3_dec_ungated["diag_auc"],
            dist_cm,
            m3_res["weight_roughness"],
            n_sig_edges=int(np.sum((m3_dec_ungated["abs_eff_peak"] > 0.1) & off)),
            n_directed_edges=int(
                np.sum(
                    (m3_dec_ungated["abs_eff_peak"] > 0.1)
                    & (m3_dec_ungated["tau_star_ms"] > N170_PARAMS["delta0_ms"])
                    & (m3_dec_ungated["dla"] > 0)
                    & off
                )
            ),
            n_polarity_corrected=int(
                np.sum(
                    (m3_dec_ungated["abs_eff_peak"] > 0.1)
                    & (m3_dec_ungated["eff_zero"] < 0)
                    & (m3_dec_ungated["eff_peak"] > 0)
                    & (m3_dec_ungated["lag_gain"] > 0)
                    & off
                )
            ),
            mean_lag_gain=float(np.mean(m3_dec_ungated["lag_gain"][off])),
            bidir_consistency=None,
            fit_elapsed_s=m3_fit_s,
            perm_elapsed_s=float(m3_fit_s * n_permutations),
            perm_time_note=f"若朴素逐次重训 {n_permutations} 次外推耗时（M3_fit × {n_permutations}）",
            m0_short_eff=m0_short_eff,
            debiased_abs_eff_mat=m4_dec["debiased_abs_eff_peak"],
        ),
        _summarize_ablation_row(
            "M4",
            "Lag-TimeGAL (CSD + 平滑岭 + 滞后 + 闭式置换 FDR 单向门控)",
            m4_dec["auc_peak"],
            m4_dec["diag_auc"],
            dist_cm,
            m3_res["weight_roughness"],
            n_sig_edges=int(m4_dec["mask_peak"].sum()),
            n_directed_edges=int(m4_dec["mask_directed_forward"].sum()),
            n_polarity_corrected=int(m4_dec["mask_polarity_corrected"].sum()),
            mean_lag_gain=float(np.mean(m4_dec["lag_gain"][off])),
            bidir_consistency=m4_dec["bidirectional_sign_consistency"],
            fit_elapsed_s=m3_fit_s,
            perm_elapsed_s=m4_perm["elapsed_s"],
            perm_time_note=f"闭式投影 P_tr 并行实测 {n_permutations} 次精确置换",
            m0_short_eff=m0_short_eff,
            debiased_abs_eff_mat=m4_dec["debiased_abs_eff_peak"],
            n_directed_positive=int(m4_dec["mask_directed_positive"].sum()),
            n_directed_negative=int(m4_dec["mask_directed_negative"].sum()),
        ),
        _summarize_ablation_row(
            "M4b",
            "M4 + 去偏效应量 + 严格双向一致性门控 (无 ICA)",
            m4b_dec["auc_peak"],
            m4b_dec["diag_auc"],
            dist_cm,
            m3_res["weight_roughness"],
            n_sig_edges=int(m4b_dec["mask_peak"].sum()),
            n_directed_edges=int(m4b_dec["mask_directed_forward"].sum()),
            n_polarity_corrected=int(m4b_dec["mask_polarity_corrected"].sum()),
            mean_lag_gain=float(np.mean(m4b_dec["lag_gain"][off])),
            bidir_consistency=m4b_dec["bidirectional_sign_consistency"],
            fit_elapsed_s=m3_fit_s,
            perm_elapsed_s=m4_perm["elapsed_s"],
            perm_time_note="复用 M4 闭式置换，仅叠加去偏与双向门控",
            m0_short_eff=m0_short_eff,
            debiased_abs_eff_mat=m4b_dec["debiased_abs_eff_peak"],
            n_directed_positive=int(m4b_dec["mask_directed_positive"].sum()),
            n_directed_negative=int(m4b_dec["mask_directed_negative"].sum()),
        ),
        _summarize_ablation_row(
            "M5",
            "M4 + 双极 EOG-ICA 去眼动 + 去偏效应量 + 严格双向一致性门控",
            m5_dec["auc_peak"],
            m5_dec["diag_auc"],
            dist_cm,
            m5_res["weight_roughness"],
            n_sig_edges=int(m5_dec["mask_peak"].sum()),
            n_directed_edges=int(m5_dec["mask_directed_forward"].sum()),
            n_polarity_corrected=int(m5_dec["mask_polarity_corrected"].sum()),
            mean_lag_gain=float(np.mean(m5_dec["lag_gain"][off])),
            bidir_consistency=m5_dec["bidirectional_sign_consistency"],
            fit_elapsed_s=m5_fit_s,
            perm_elapsed_s=m5_perm["elapsed_s"],
            perm_time_note=f"ICA 去眼动后闭式投影 P_tr 实测 {n_permutations} 次精确置换",
            m0_short_eff=m0_short_eff,
            debiased_abs_eff_mat=m5_dec["debiased_abs_eff_peak"],
            n_directed_positive=int(m5_dec["mask_directed_positive"].sum()),
            n_directed_negative=int(m5_dec["mask_directed_negative"].sum()),
        ),
    ]

    # 计算条件差异波（Face - Scrambled Face）用于静态图与 Web 波形对齐面板
    data_avg = ep_avg.get_data(copy=True)
    data_csd = ep_csd.get_data(copy=True)
    data_ica_csd = ep_ica_csd.get_data(copy=True)
    erp_diff_avg = data_avg[y == 1].mean(axis=0) - data_avg[y == 0].mean(axis=0)
    erp_diff_csd = data_csd[y == 1].mean(axis=0) - data_csd[y == 0].mean(axis=0)
    erp_diff_ica_csd = data_ica_csd[y == 1].mean(axis=0) - data_ica_csd[y == 0].mean(axis=0)

    exemplar_m4 = _select_exemplar_edge(ch_names, m4_dec, dist_cm)
    exemplar_m5 = _select_exemplar_edge(ch_names, m5_dec, dist_cm)

    # 生成 5 张出版级静态图（保留原有 4 张并新增图 5 专项诊断 M4 -> M4b -> M5）
    distance_profiles = _plot_fig1_microscope_and_decay(
        out_dir, ch_names, info, dist_cm, m0_256["auc_matrix"], m1_256["auc_matrix"], m2_auc, m4_dec
    )
    _plot_fig2_directed_scalp_flow(out_dir, ch_names, pos2d, m0_256["auc_matrix"], m5_dec)
    _plot_fig3_exemplar_tuning_and_alignment(
        out_dir, ch_names, m5_res, m5_perm, m5_dec, m5_bi, erp_diff_ica_csd, ep_ica_csd.times, dist_cm, exemplar_m5
    )
    _plot_fig4_ablation_summary(out_dir, ablation_rows)
    _plot_fig5_ica_bidir_debiased(
        out_dir,
        ch_names,
        dist_cm,
        ica_summary,
        baseline_vc,
        m4_dec,
        m4b_dec,
        m5_dec,
        m2_debiased_mean=float(np.mean(m4_dec["debiased_abs_eff_zero"][off])),
        m4_raw_mean=float(np.mean(m4_dec["abs_eff_peak"][off])),
        m4_deb_mean=float(np.mean(m4_dec["debiased_abs_eff_peak"][off])),
        m5_raw_mean=float(np.mean(m5_dec["abs_eff_peak"][off])),
        m5_deb_mean=float(np.mean(m5_dec["debiased_abs_eff_peak"][off])),
    )

    def _extract_top_directed(dec_obj: dict) -> list[dict]:
        rows = []
        for i in range(len(ch_names)):
            for j in range(len(ch_names)):
                if i != j and dec_obj["mask_directed_forward"][i, j]:
                    rows.append(
                        {
                            "src": ch_names[i],
                            "tgt": ch_names[j],
                            "dist_cm": round(float(dist_cm[i, j]), 2),
                            "polarity": "positive" if dec_obj["eff_peak"][i, j] >= 0.0 else "negative",
                            "bidir_consistent": bool(dec_obj["mask_directed_bidir"][i, j]),
                            "auc_zero": round(float(dec_obj["auc_zero"][i, j]), 4),
                            "auc_peak": round(float(dec_obj["auc_peak"][i, j]), 4),
                            "debiased_abs_eff_peak": (
                                None
                                if dec_obj["debiased_abs_eff_peak"] is None
                                else round(float(dec_obj["debiased_abs_eff_peak"][i, j]), 4)
                            ),
                            "tau_star_ms": round(float(dec_obj["tau_star_ms"][i, j]), 2),
                            "rev_tau_star_ms": round(float(dec_obj["tau_star_ms"][j, i]), 2),
                            "lag_gain": round(float(dec_obj["lag_gain"][i, j]), 4),
                            "dla": round(float(dec_obj["dla"][i, j]), 4),
                            "q_peak": float(f"{dec_obj['q_peak'][i, j]:.3e}"),
                            "q_lag": float(f"{dec_obj['q_lag'][i, j]:.3e}"),
                            "polarity_corrected": bool(dec_obj["mask_polarity_corrected"][i, j]),
                        }
                    )
        rows.sort(key=lambda r: r["lag_gain"] * abs(r["auc_peak"] - 0.5), reverse=True)
        return rows

    top_directed_m4 = _extract_top_directed(m4_dec)
    top_directed_m4b = _extract_top_directed(m4b_dec)
    top_directed_m5 = _extract_top_directed(m5_dec)

    # 导出 metrics.json
    metrics = {
        "environment": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "sklearn": sklearn.__version__,
            "pooch": pooch.__version__,
            "chinese_font_loaded": has_cjk_font,
        },
        "params": {**N170_PARAMS, "n_permutations": int(n_permutations), "seed": int(seed)},
        "dataset_summary": {
            "n_trials": int(len(y)),
            "n_face": int(y.sum()),
            "n_scrambled_face": int((y == 0).sum()),
            "n_eeg_channels": int(len(ch_names)),
            "ch_names": ch_names,
            "window_n_samples_256Hz": int(len(m3_res["window_times_s"])),
            "n_lags": int(len(m3_res["lag_times_ms"])),
            "lag_step_ms": float(m3_res["lag_times_ms"][1] - m3_res["lag_times_ms"][0]),
            "lag_range_ms": [float(m3_res["lag_times_ms"][0]), float(m3_res["lag_times_ms"][-1])],
        },
        "resampling_consistency_1024_vs_256": {
            "offdiag_pearson_r": resample_corr,
            "offdiag_mad_auc": resample_mad,
            "diag_mad_auc": resample_diag_mad,
        },
        "ica_summary": ica_summary,
        "baseline_spatial_correlation_neg200_0ms": {
            k: {
                "mean_offdiag_abs_r": v["mean_offdiag_abs_r"],
                "short_lt6cm_abs_r": v["short_lt6cm_abs_r"],
                "long_ge10cm_abs_r": v["long_ge10cm_abs_r"],
            }
            for k, v in baseline_vc.items()
        },
        "ablation": ablation_rows,
        "avgref_lag_timegal_summary": {
            "fdr_peak_edges": int(avg_dec["mask_peak"].sum()),
            "fdr_zero_edges": int(avg_dec["mask_zero"].sum()),
            "directed_forward_edges": int(avg_dec["mask_directed_forward"].sum()),
            "directed_bidir_edges": int(avg_dec["mask_directed_bidir"].sum()),
            "zero_lag_shared_edges": int(avg_dec["mask_zero_lag_shared"].sum()),
            "polarity_corrected_edges": int(avg_dec["mask_polarity_corrected"].sum()),
            "debiased_offdiag_abs_eff_mean": float(np.mean(avg_dec["debiased_abs_eff_peak"][off])),
            "short_lt6cm_abs_eff_peak": float(np.mean(avg_dec["abs_eff_peak"][short_mask])),
            "perm_elapsed_s": float(avg_perm["elapsed_s"]),
        },
        "m4_csd_summary": {
            "fdr_peak_edges": int(m4_dec["mask_peak"].sum()),
            "fdr_zero_edges": int(m4_dec["mask_zero"].sum()),
            "directed_forward_edges": int(m4_dec["mask_directed_forward"].sum()),
            "directed_bidir_edges": int(m4b_dec["mask_directed_forward"].sum()),
            "directed_mutual_fdr_edges": int(m4b_dec["mask_directed_mutual_fdr"].sum()),
            "directed_positive_unidir": int(m4_dec["mask_directed_positive"].sum()),
            "directed_negative_unidir": int(m4_dec["mask_directed_negative"].sum()),
            "directed_positive_bidir": int(m4b_dec["mask_directed_positive"].sum()),
            "directed_negative_bidir": int(m4b_dec["mask_directed_negative"].sum()),
            "zero_lag_shared_edges": int(m4_dec["mask_zero_lag_shared"].sum()),
            "broad_shared_edges": int(m4_dec["mask_broad_shared"].sum()),
            "polarity_corrected_edges": int(m4_dec["mask_polarity_corrected"].sum()),
            "polarity_corrected_sig_lag_edges": int(m4_dec["mask_polarity_corrected_sig_lag"].sum()),
            "debiased_offdiag_abs_eff_mean": float(np.mean(m4_dec["debiased_abs_eff_peak"][off])),
            "debiased_zero_abs_eff_mean": float(np.mean(m4_dec["debiased_abs_eff_zero"][off])),
            "bidirectional_sign_consistency": (
                None
                if not np.isfinite(m4_dec["bidirectional_sign_consistency"])
                else float(m4_dec["bidirectional_sign_consistency"])
            ),
            "bidirectional_mismatch_ms": (
                None
                if not np.isfinite(m4_dec["bidirectional_mismatch_ms"])
                else float(m4_dec["bidirectional_mismatch_ms"])
            ),
            "best_within_sensor": {
                "ch_name": ch_names[int(np.argmax(m4_dec["diag_auc"]))],
                "auc": float(np.max(m4_dec["diag_auc"])),
            },
            "exemplar_edge": {
                "src": ch_names[exemplar_m4[0]],
                "tgt": ch_names[exemplar_m4[1]],
                "selection_reason": exemplar_m4[2],
                "tau_star_ms": float(m4_dec["tau_star_ms"][exemplar_m4[0], exemplar_m4[1]]),
                "auc_zero": float(m4_dec["auc_zero"][exemplar_m4[0], exemplar_m4[1]]),
                "auc_peak": float(m4_dec["auc_peak"][exemplar_m4[0], exemplar_m4[1]]),
                "lag_gain": float(m4_dec["lag_gain"][exemplar_m4[0], exemplar_m4[1]]),
                "dla": float(m4_dec["dla"][exemplar_m4[0], exemplar_m4[1]]),
            },
            "top_directed_edges_unidir": top_directed_m4[:20],
            "top_directed_edges_bidir": top_directed_m4b[:20],
            "perm_elapsed_s": float(m4_perm["elapsed_s"]),
            "speedup_vs_naive_m3_refit": float((m3_fit_s * n_permutations) / max(m4_perm["elapsed_s"], 1e-6)),
        },
        "m5_csd_ica_bidir_summary": {
            "fdr_peak_edges": int(m5_dec["mask_peak"].sum()),
            "fdr_zero_edges": int(m5_dec["mask_zero"].sum()),
            "directed_unidir_edges": int(m5_dec["mask_directed_unidir"].sum()),
            "directed_bidir_edges": int(m5_dec["mask_directed_forward"].sum()),
            "directed_mutual_fdr_edges": int(m5_dec["mask_directed_mutual_fdr"].sum()),
            "directed_positive_bidir": int(m5_dec["mask_directed_positive"].sum()),
            "directed_negative_bidir": int(m5_dec["mask_directed_negative"].sum()),
            "zero_lag_shared_edges": int(m5_dec["mask_zero_lag_shared"].sum()),
            "broad_shared_edges": int(m5_dec["mask_broad_shared"].sum()),
            "polarity_corrected_edges": int(m5_dec["mask_polarity_corrected"].sum()),
            "polarity_corrected_sig_lag_edges": int(m5_dec["mask_polarity_corrected_sig_lag"].sum()),
            "debiased_offdiag_abs_eff_mean": float(np.mean(m5_dec["debiased_abs_eff_peak"][off])),
            "debiased_zero_abs_eff_mean": float(np.mean(m5_dec["debiased_abs_eff_zero"][off])),
            "bidirectional_sign_consistency": (
                None
                if not np.isfinite(m5_dec["bidirectional_sign_consistency"])
                else float(m5_dec["bidirectional_sign_consistency"])
            ),
            "bidirectional_mismatch_ms": (
                None
                if not np.isfinite(m5_dec["bidirectional_mismatch_ms"])
                else float(m5_dec["bidirectional_mismatch_ms"])
            ),
            "best_within_sensor": {
                "ch_name": ch_names[int(np.argmax(m5_dec["diag_auc"]))],
                "auc": float(np.max(m5_dec["diag_auc"])),
            },
            "top_source_hubs": [
                {"ch_name": ch_names[idx], "net_dla": round(float(m5_dec["node_net_dla"][idx]), 4)}
                for idx in np.argsort(m5_dec["node_net_dla"])[::-1][:5]
            ],
            "top_sink_hubs": [
                {"ch_name": ch_names[idx], "net_dla": round(float(m5_dec["node_net_dla"][idx]), 4)}
                for idx in np.argsort(m5_dec["node_net_dla"])[:5]
            ],
            "exemplar_edge": {
                "src": ch_names[exemplar_m5[0]],
                "tgt": ch_names[exemplar_m5[1]],
                "selection_reason": exemplar_m5[2],
                "tau_star_ms": float(m5_dec["tau_star_ms"][exemplar_m5[0], exemplar_m5[1]]),
                "auc_zero": float(m5_dec["auc_zero"][exemplar_m5[0], exemplar_m5[1]]),
                "auc_peak": float(m5_dec["auc_peak"][exemplar_m5[0], exemplar_m5[1]]),
                "lag_gain": float(m5_dec["lag_gain"][exemplar_m5[0], exemplar_m5[1]]),
                "dla": float(m5_dec["dla"][exemplar_m5[0], exemplar_m5[1]]),
            },
            "top_directed_edges": top_directed_m5[:20],
            "perm_elapsed_s": float(m5_perm["elapsed_s"]),
        },
        "distance_profiles": distance_profiles,
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {metrics_path}")

    # 导出零后端四联交互看板数据包 web_payload.json（三轨道：CSD+ICA M5 / CSD M4 / AvgRef）
    web_payload = {
        "meta": {
            "title": "Lag-TimeGAL：脑电跨位置滞后泛化、EOG-ICA 去眼动与双向门控交互看板",
            "dataset": "ERP-CORE N170 sub-001 (Face vs Scrambled Face)",
            "sfreq_Hz": float(N170_PARAMS["target_sfreq_Hz"]),
            "n_trials": int(len(y)),
            "n_face": int(y.sum()),
            "n_scrambled_face": int((y == 0).sum()),
            "n_channels": int(len(ch_names)),
            "n_permutations": int(n_permutations),
            "cv_splits": int(N170_PARAMS["cv_splits"]),
            "fdr_alpha": float(N170_PARAMS["fdr_alpha"]),
            "delta0_ms": float(N170_PARAMS["delta0_ms"]),
            "bidir_tol_ms": float(N170_PARAMS["bidir_tol_ms"]),
            "ica_excluded_ics": ica_summary["excluded_ics"],
            "seed": int(seed),
            "disclaimer": (
                "注：头皮层跨位置滞后泛化反映表观神经表征的时间迁移与统计不对称性，"
                "并非严格皮层突触因果连接；数据为单被试 ERP-CORE N170 sub-001 消融演示，"
                f"M5 轨道经双极 EOG 引导 ICA 剔除眼动成分 {ica_summary['excluded_ics']} 并施加去偏与严格双向一致性门控。"
            ),
        },
        "channels": [
            {
                "index": int(idx),
                "name": ch_names[idx],
                "x": round(float(pos2d[idx, 0]), 4),
                "y": round(float(pos2d[idx, 1]), 4),
            }
            for idx in range(len(ch_names))
        ],
        "anatomical_order": [int(i) for i in order],
        "ordered_names": ordered_names,
        "lobe_groups": lobe_groups,
        "dist_cm": np.round(dist_cm, 2).tolist(),
        "lag_samples": [int(s) for s in m3_res["lag_samples"]],
        "lag_times_ms": [round(float(v), 3) for v in m3_res["lag_times_ms"]],
        "zero_lag_idx": int(m3_res["zero_lag_idx"]),
        "window_times_ms": [round(float(v * 1000.0), 2) for v in m3_res["window_times_s"]],
        "default_track": "csd_ica",
        "default_edge": {"src": int(exemplar_m5[0]), "tgt": int(exemplar_m5[1])},
        "m0_eff_zero": np.round(m0_256["auc_matrix"] - 0.5, 4).tolist(),
        "ica_summary": ica_summary,
        "baseline_spatial_corr": metrics["baseline_spatial_correlation_neg200_0ms"],
        "ablation": ablation_rows,
        "tracks": {
            "csd_ica": _build_track_web_payload(
                "csd_ica", "µV/m²", ch_names, order, m5_res, m5_perm, m5_dec, m5_bi,
                erp_diff_ica_csd, ep_ica_csd.times, scale_to_display=1e6,
            ),
            "csd": _build_track_web_payload(
                "csd", "µV/m²", ch_names, order, m3_res, m4_perm, m4_dec, m4_bi,
                erp_diff_csd, ep_csd.times, scale_to_display=1e6,
            ),
            "avgref": _build_track_web_payload(
                "avgref", "µV", ch_names, order, avg_lag_res, avg_perm, avg_dec, avg_bi,
                erp_diff_avg, ep_avg.times, scale_to_display=1e6,
            ),
        },
    }
    web_path = out_dir / "web_payload.json"
    web_path.write_text(json.dumps(web_payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"Saved: {web_path} ({web_path.stat().st_size / 1024.0:.1f} KB)")

    # 控制台打印 M0–M5 消融简表
    print("\n--- M0–M5 完整消融结果摘要 ---")
    for row in ablation_rows:
        deb_str = "--" if row["debiased_offdiag_abs_eff_mean"] is None else f"{row['debiased_offdiag_abs_eff_mean']:.3f}"
        print(
            f"{row['model_id']:3s}: within={row['within_sensor_auc_mean']:.3f} (max {row['within_sensor_auc_max']:.3f}) | "
            f"off|E|={row['offdiag_abs_eff_mean']:.3f} (去偏 {deb_str}) | <6cm={row['short_lt6cm_abs_eff']:.3f} | "
            f"rough={row['weight_roughness_mean']:.2f} | edges={row['n_selected_edges']} | "
            f"dir={row['n_directed_forward_edges']} (正{row['n_directed_positive_edges']}/反{row['n_directed_negative_edges']}) | "
            f"bidir={row['bidirectional_sign_consistency']} | pol_corr={row['n_polarity_corrected_edges']} | "
            f"perm={row['perm_elapsed_s']}"
        )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行阶段二 ERP-CORE N170 M0–M5 消融实验。")
    parser.add_argument(
        "--download",
        action="store_true",
        help="允许下载缺失的 ERP-CORE N170 sub-001 数据集（约 94 MB）。",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures" / "lag-timegal-n170",
        help="输出目录（默认 figures/lag-timegal-n170）。",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=N170_PARAMS["n_permutations"],
        help="闭式精确置换次数（默认 1000）。",
    )
    parser.add_argument("--seed", type=int, default=N170_PARAMS["seed"], help="随机种子（默认 42）。")
    args = parser.parse_args()
    run_n170_ablation(
        download=args.download,
        output_dir=args.output_dir,
        n_permutations=args.n_permutations,
        seed=args.seed,
    )
