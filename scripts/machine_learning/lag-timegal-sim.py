"""阶段一：已知真值的多源合成头皮 EEG 验证（零下载、先闭环）。

流程位置：合成 Raw/Epochs（30 导标准 10-20 电极、colin27_1020 head 坐标系）→ 预处理
（基线校正、平均参考 / CSD 表面拉普拉斯对照）→ Lag-GAL 滞后张量 → 闭式精确置换与
FDR 门控 → 真值恢复定量评估。

数据集：纯合成多源头皮 EEG（零下载），固定随机种子 42：
- 30 导标准 10-20 电极（与 ERP-CORE N170 相同通道集），``sfreq = 256.0 Hz``；
- 200 条两类试次（每类 100 条），时间窗 ``[-0.20, 0.60] s``，基线 ``[-0.20, 0.00] s``；
- 背景信号采用球面测地容积传导混合的 1/f 粉红脑电噪声（单位 ``V``）；
- 埋入 4 个独立可证伪真值场景：
  - 场景 A：额叶零滞后容积传导干扰（``Fz/FCz/F3/F4``，``τ_true = 0 ms``）
  - 场景 B：枕叶到右颞枕有向延迟传播（``Oz -> P8/PO8``，``τ_true = +35 ms``）
  - 场景 C：双相波半周期偏移导致的零滞后假反极性陷阱（``O1 -> P7``，``τ_true = +40 ms``）
  - 场景 D：纯噪声随机标签零假设校准（验证 FDR α = 0.05 假阳性率受控）
- 另含多滞后真值扫描（``τ_true ∈ {0, 12, 20, 28, 35, 44, 52} ms``），用于定量评估滞后估计精度。

运行方式：
    python scripts/machine_learning/lag-timegal-sim.py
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
import mne
import numpy as np
import scipy
import sklearn

ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import lag_timegal_core as core  # noqa: E402

# 与 ERP-CORE N170 一致的 30 导标准 10-20 头皮电极
SIM_CH_NAMES = [
    "Fp1", "F3", "F7", "FC3", "C3", "C5", "P3", "P7", "P9", "PO7",
    "PO3", "O1", "Oz", "Pz", "CPz", "Fp2", "Fz", "F4", "F8", "FC4",
    "FCz", "Cz", "C4", "C6", "P4", "P8", "P10", "PO8", "PO4", "O2",
]

SIM_PARAMS = {
    "seed": 42,
    "n_trials": 200,
    "sfreq_Hz": 256.0,
    "tmin_s": -0.20,
    "tmax_s": 0.60,
    "baseline_s": [-0.20, 0.0],
    "window_s": [0.05, 0.25],
    "max_lag_ms": 60.0,
    "delta0_ms": 8.0,
    "cv_splits": 5,
    "n_permutations": 500,
    "fdr_alpha": 0.05,
    "csd_params": {"stiffness": 4, "lambda2": 1e-5, "n_legendre_terms": 50},
    "bg_volume_conduction_sigma_cm": 4.5,
    "bg_pink_exponent": 1.2,
    "bg_rms_uV": 7.5,
    "sensor_white_rms_uV": 1.5,
}


def make_sim_info(sfreq: float = 256.0) -> tuple[mne.Info, np.ndarray]:
    """创建 30 导 colin27_1020 head 坐标系 Info 对象及球面测地距离矩阵（cm）。"""
    info = mne.create_info(ch_names=list(SIM_CH_NAMES), sfreq=sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("colin27_1020")
    info.set_montage(montage, match_case=False)
    dist_cm, _ = core.compute_geodesic_distance_matrix(info)
    return info, dist_cm


def _generate_pink_background(
    rng: np.random.Generator,
    n_trials: int,
    n_channels: int,
    n_times: int,
    sfreq: float,
    dist_cm: np.ndarray,
    vc_sigma_cm: float = 4.5,
    pink_exp: float = 1.2,
    bg_rms_v: float = 7.5e-6,
    sensor_noise_v: float = 1.5e-6,
) -> np.ndarray:
    """生成经球面容积传导混合的 1/f 粉红脑电背景噪声（单位 V）。"""
    pad = 64
    n_fft_len = n_times + 2 * pad
    white = rng.standard_normal((n_trials, n_channels, n_fft_len))
    freqs = np.fft.rfftfreq(n_fft_len, d=1.0 / sfreq)
    spec = np.fft.rfft(white, axis=-1)

    # 限制在 0.5–35 Hz 生理 EEG 频带内并按 1 / f^(beta/2) 整形
    amp_shape = np.zeros_like(freqs)
    band = (freqs >= 0.5) & (freqs <= 35.0)
    amp_shape[band] = freqs[band] ** (-0.5 * pink_exp)
    spec *= amp_shape[None, None, :]
    pink = np.fft.irfft(spec, n=n_fft_len, axis=-1)[..., pad : pad + n_times]

    # 归一化每个源的均方根幅度后再经球面容积传导核前向混合
    pink /= np.maximum(np.std(pink, axis=-1, keepdims=True), 1e-12)
    vc_kernel = np.exp(-0.5 * (dist_cm / vc_sigma_cm) ** 2)
    vc_kernel /= np.sqrt(np.sum(vc_kernel**2, axis=1, keepdims=True))
    mixed = np.einsum("ij,njt->nit", vc_kernel, pink) * bg_rms_v
    mixed += rng.normal(0.0, sensor_noise_v, size=mixed.shape)
    return mixed


def simulate_scenario(
    scenario: str,
    n_trials: int = 200,
    sfreq: float = 256.0,
    seed: int = 42,
    tau_override_ms: float | None = None,
    apply_avg_ref: bool = True,
) -> tuple[mne.EpochsArray, np.ndarray, dict]:
    """按指定物理真值场景生成合成头皮 EEG EpochsArray（单位 V，head 坐标系）。

    Parameters
    ----------
    scenario : {"A_zero_lag", "B_delayed", "C_polarity_trap", "D_null"}
    tau_override_ms : float | None
        用于多滞后真值扫描时覆盖场景 B 的传导滞后毫秒数。
    """
    rng = np.random.default_rng(seed)
    info, dist_cm = make_sim_info(sfreq=sfreq)
    n_channels = len(SIM_CH_NAMES)
    ch_idx = {name: i for i, name in enumerate(SIM_CH_NAMES)}

    tmin = SIM_PARAMS["tmin_s"]
    tmax = SIM_PARAMS["tmax_s"]
    n_times = int(round((tmax - tmin) * sfreq)) + 1
    times = tmin + np.arange(n_times, dtype=np.float64) / sfreq

    # 类别平衡：前一半为 0，后一半为 1，再随机打乱顺序
    y = np.array([0] * (n_trials // 2) + [1] * (n_trials - n_trials // 2), dtype=int)
    rng.shuffle(y)

    data = _generate_pink_background(
        rng=rng,
        n_trials=n_trials,
        n_channels=n_channels,
        n_times=n_times,
        sfreq=sfreq,
        dist_cm=dist_cm,
        vc_sigma_cm=SIM_PARAMS["bg_volume_conduction_sigma_cm"],
        pink_exp=SIM_PARAMS["bg_pink_exponent"],
        bg_rms_v=SIM_PARAMS["bg_rms_uV"] * 1e-6,
        sensor_noise_v=SIM_PARAMS["sensor_white_rms_uV"] * 1e-6,
    )

    pos_mask = y == 1
    n_pos = int(np.sum(pos_mask))
    meta: dict = {"scenario": scenario, "seed": int(seed), "sfreq_Hz": float(sfreq)}

    if scenario == "A_zero_lag":
        # 场景 A：额叶单偶极子源在 150 ms 同步投射到 Fz/FCz/F3/F4（tau_true = 0 ms）
        # 将偶极子中心置于 Fz/FCz 额中央交界处，使 Fz/FCz/F3/F4 在平均参考后均保有清晰同步信噪比
        frontal_idx = [ch_idx[c] for c in ("Fz", "FCz", "F3", "F4")]
        dist_frontal = np.mean(dist_cm[frontal_idx], axis=0)
        spatial_w = np.exp(-0.5 * (dist_frontal / 5.5) ** 2)
        amp_jitter = rng.normal(1.0, 0.12, size=(n_pos, 1))
        lat_jitter = rng.normal(0.0, 0.003, size=(n_pos, 1))
        wave = 13.0e-6 * amp_jitter * np.exp(
            -0.5 * ((times[None, :] - (0.150 + lat_jitter)) / 0.018) ** 2
        )
        data[pos_mask] += spatial_w[None, :, None] * wave[:, None, :]
        meta.update(
            {
                "description": "额叶单偶极子零滞后容积传导干扰",
                "target_group": ["Fz", "FCz", "F3", "F4"],
                "tau_true_ms": 0.0,
            }
        )

    elif scenario == "B_delayed":
        # 场景 B：枕叶 Oz (110 ms) 经 tau_true (+35 ms) 延迟传导至右颞枕 P8/PO8 (145 ms)
        tau_ms = 35.0 if tau_override_ms is None else float(tau_override_ms)
        tau_s = tau_ms / 1000.0
        src_i = ch_idx["Oz"]
        tgt_i = ch_idx["P8"]
        # 局部源空间展布（sigma = 2.4 cm），保证 Oz 与 P8（球面距 ~8 cm）无强零滞后串扰
        w_src = np.exp(-0.5 * (dist_cm[src_i] / 2.4) ** 2)
        w_tgt = np.exp(-0.5 * (dist_cm[tgt_i] / 2.4) ** 2)

        amp_shared = rng.normal(1.0, 0.12, size=(n_pos, 1))
        lat_shared = rng.normal(0.0, 0.003, size=(n_pos, 1))
        t_src = 0.110 + lat_shared
        t_tgt = 0.110 + tau_s + lat_shared
        wave_src = 8.5e-6 * amp_shared * np.exp(-0.5 * ((times[None, :] - t_src) / 0.015) ** 2)
        wave_tgt = (
            8.2e-6
            * (amp_shared * rng.normal(1.0, 0.08, size=(n_pos, 1)))
            * np.exp(-0.5 * ((times[None, :] - t_tgt) / 0.015) ** 2)
        )
        data[pos_mask] += w_src[None, :, None] * wave_src[:, None, :]
        data[pos_mask] += w_tgt[None, :, None] * wave_tgt[:, None, :]
        meta.update(
            {
                "description": f"枕叶 Oz 向右颞枕 P8/PO8 有向延迟传播 (tau_true={tau_ms:+.1f} ms)",
                "source_ch": "Oz",
                "target_ch": "P8",
                "secondary_target_ch": "PO8",
                "tau_true_ms": tau_ms,
                "geodesic_dist_cm": float(dist_cm[src_i, tgt_i]),
            }
        )

    elif scenario == "C_polarity_trap":
        # 场景 C：双相正负波经半周期偏移 (+40 ms) 从 O1 传至 P7，使 Δτ=0 呈现虚假反极性
        tau_ms = 40.0 if tau_override_ms is None else float(tau_override_ms)
        tau_s = tau_ms / 1000.0
        half_period_s = tau_s  # 半周期 = 40 ms -> 周期 T = 80 ms (12.5 Hz 双相 ERP 复合波)
        src_i = ch_idx["O1"]
        tgt_i = ch_idx["P7"]
        w_src = np.exp(-0.5 * (dist_cm[src_i] / 2.2) ** 2)
        w_tgt = np.exp(-0.5 * (dist_cm[tgt_i] / 2.2) ** 2)

        amp_shared = rng.normal(1.0, 0.12, size=(n_pos, 1))
        lat_shared = rng.normal(0.0, 0.002, size=(n_pos, 1))
        t_c = 0.130 + lat_shared
        # 紧凑瞬态高斯包络 (sigma = 22 ms)：零滞后反相重叠约 -0.44，滞后 +40 ms 同相重叠 +1.00
        sigma_w = 0.022

        def _biphasic(t_grid: np.ndarray, center: np.ndarray) -> np.ndarray:
            dt = t_grid - center
            return np.exp(-0.5 * (dt / sigma_w) ** 2) * np.sin(
                np.pi * dt / half_period_s
            )

        wave_src = 9.5e-6 * amp_shared * _biphasic(times[None, :], t_c)
        wave_tgt = (
            9.2e-6
            * (amp_shared * rng.normal(1.0, 0.08, size=(n_pos, 1)))
            * _biphasic(times[None, :], t_c + tau_s)
        )
        data[pos_mask] += w_src[None, :, None] * wave_src[:, None, :]
        data[pos_mask] += w_tgt[None, :, None] * wave_tgt[:, None, :]
        meta.update(
            {
                "description": f"双相波半周期偏移零滞后假反极性陷阱 (O1 -> P7, tau_true={tau_ms:+.1f} ms)",
                "source_ch": "O1",
                "target_ch": "P7",
                "tau_true_ms": tau_ms,
                "geodesic_dist_cm": float(dist_cm[src_i, tgt_i]),
            }
        )

    elif scenario == "D_null":
        # 场景 D：纯噪声零假设校准（完全无条件差异信号，仅保留真实空间相关的 1/f 背景 EEG）
        meta.update(
            {
                "description": "纯 1/f 容积传导背景噪声与随机标签零假设校准",
                "tau_true_ms": None,
            }
        )
    else:
        raise ValueError(f"未知合成场景：{scenario}。")

    events = np.column_stack(
        (
            np.arange(n_trials, dtype=int) * (n_times + 20),
            np.zeros(n_trials, dtype=int),
            y + 1,
        )
    )
    event_id = {"control": 1, "target": 2}
    epochs = mne.EpochsArray(
        data,
        info,
        events=events,
        tmin=tmin,
        event_id=event_id,
        baseline=tuple(SIM_PARAMS["baseline_s"]),
        verbose=False,
    )
    if apply_avg_ref:
        epochs.set_eeg_reference("average", projection=False, verbose=False)
    return epochs, y, meta


def evaluate_scenario(
    epochs: mne.EpochsArray,
    y: np.ndarray,
    n_permutations: int = 500,
    seed: int = 42,
    n_jobs: int | None = None,
) -> dict:
    """对单个合成场景运行完整 Lag-TimeGAL 解码、闭式置换与指标分解。"""
    t0 = time.perf_counter()
    lag_res = core.compute_lag_gal(
        epochs,
        y,
        window=tuple(SIM_PARAMS["window_s"]),
        max_lag_ms=SIM_PARAMS["max_lag_ms"],
        random_state=seed,
        return_fold_artifacts=True,
    )
    perm_res = core.fast_permutation_lag_gal(
        lag_res,
        y,
        n_permutations=n_permutations,
        random_state=seed,
        n_jobs=n_jobs,
    )
    dec = core.decompose_lag_metrics(
        lag_res["lag_gal"],
        lag_res["lag_times_ms"],
        lag_samples=lag_res["lag_samples"],
        p_peak=perm_res["p_peak"],
        p_lag=perm_res["p_lag"],
        p_zero=perm_res["p_zero"],
        delta0_ms=SIM_PARAMS["delta0_ms"],
        alpha=SIM_PARAMS["fdr_alpha"],
        fdr_method="indep",
    )
    bi = core.compute_haufe_bi_timegal(
        lag_res["lag_gal"],
        dec["tau_star_samples"],
        dec["mask_peak"],
        lag_res["haufe_patterns"],
        best_lag_idx=dec["best_lag_idx"],
    )
    return {
        "lag_res": lag_res,
        "perm_res": perm_res,
        "dec": dec,
        "bi": bi,
        "total_elapsed_s": float(time.perf_counter() - t0),
    }


def _save_fig(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=180, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def _plot_fig1_recovery_and_scatter(
    out_dir: Path,
    sweep_rows: list[dict],
    scenario_summary: dict,
) -> None:
    """图 1：多滞后真值恢复散点（τ_hat vs τ_true）与四场景定量验证汇总。"""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), facecolor="white")

    # 左图：多滞后真值恢复散点（含正向 Oz->P8 与反向 P8->Oz）
    ax = axes[0]
    fwd_true = np.array([r["tau_true_ms"] for r in sweep_rows])
    fwd_est = np.array([r["tau_hat_fwd_ms"] for r in sweep_rows])
    rev_true = np.array([-r["tau_true_ms"] for r in sweep_rows if r["tau_true_ms"] > 0])
    rev_est = np.array([r["tau_hat_rev_ms"] for r in sweep_rows if r["tau_true_ms"] > 0])

    grid = np.linspace(-60, 60, 121)
    ax.fill_between(grid, grid - 5.0, grid + 5.0, color="#dbeafe", alpha=0.65, label="±5 ms 容差带")
    ax.plot(grid, grid, "--", color="#475569", lw=1.4, label="理想对角线 (y = x)")
    ax.scatter(
        fwd_true, fwd_est, s=72, color="#c2410c", edgecolor="white", linewidth=0.9,
        zorder=4, label="正向 Oz → P8 估计滞后"
    )
    ax.scatter(
        rev_true, rev_est, s=68, marker="s", color="#1d4e89", edgecolor="white", linewidth=0.9,
        zorder=4, label="反向 P8 → Oz 估计滞后"
    )
    all_t = np.concatenate([fwd_true, rev_true])
    all_e = np.concatenate([fwd_est, rev_est])
    mae_fwd = float(np.mean(np.abs(fwd_est - fwd_true)))
    mae_all = float(np.mean(np.abs(all_e - all_t)))
    corr = float(np.corrcoef(all_t, all_e)[0, 1])
    ax.text(
        0.04, 0.95,
        f"正向 MAE = {mae_fwd:.2f} ms\n双向 MAE = {mae_all:.2f} ms\n"
        f"Pearson r = {corr:.4f}\n滞后步长 = {1000.0/256.0:.2f} ms",
        transform=ax.transAxes, va="top", fontsize=9.2,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf9", edgecolor="#cbd5e1"),
    )
    ax.set_xlim(-62, 62)
    ax.set_ylim(-62, 62)
    ax.axhline(0, color="#94a3b8", lw=0.8, ls=":")
    ax.axvline(0, color="#94a3b8", lw=0.8, ls=":")
    ax.set_xlabel("真实传导滞后 τ_true (ms)")
    ax.set_ylabel("Lag-TimeGAL 估计滞后 τ* (ms)")
    ax.set_title("A. 多滞后真值恢复精度（含双向一致性检验）", fontweight="bold")
    ax.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.8)
    ax.grid(alpha=0.25)

    # 右图：四类真值场景核心指标对比
    ax2 = axes[1]
    labels = [
        "场景 A\n零滞后容积传导\n(Fz↔FCz)",
        "场景 B\n有向延迟传播\n(Oz→P8 +35ms)",
        "场景 C\n假反极性陷阱\n(O1→P7 +40ms)",
        "场景 D\n纯噪声零假设\n(全脑均值)",
    ]
    zero_vals = [
        scenario_summary["A_zero_lag"]["fz_fcz_auc_zero"],
        scenario_summary["B_delayed"]["oz_p8_auc_zero"],
        scenario_summary["C_polarity_trap"]["o1_p7_auc_zero"],
        scenario_summary["D_null"]["mean_offdiag_auc_zero"],
    ]
    peak_vals = [
        scenario_summary["A_zero_lag"]["fz_fcz_auc_peak"],
        scenario_summary["B_delayed"]["oz_p8_auc_peak"],
        scenario_summary["C_polarity_trap"]["o1_p7_auc_peak"],
        scenario_summary["D_null"]["mean_offdiag_auc_peak"],
    ]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax2.bar(x - w / 2, zero_vals, width=w, color="#64748b", label="标准零滞后 GAL (Δτ = 0 ms)")
    b2 = ax2.bar(x + w / 2, peak_vals, width=w, color="#c2410c", label="Lag-TimeGAL 峰值 (Δτ = τ*)")
    ax2.axhline(0.5, color="#0f172a", lw=1.1, ls="--", label="随机水平 (AUC = 0.50)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015 if h >= 0.5 else h - 0.045,
                f"{h:.2f}",
                ha="center",
                va="bottom" if h >= 0.5 else "top",
                fontsize=8.5,
                fontweight="bold",
            )
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("5 折交叉验证 ROC-AUC")
    ax2.set_title("B. 四个合成真值场景：零滞后 vs 滞后解析解码对比", fontweight="bold")
    ax2.legend(loc="lower left", frameon=True, facecolor="white", fontsize=8.5)
    ax2.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "阶段一合成头皮 EEG（30 导 colin27_1020，256 Hz，200 试次）真值恢复验证",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "01-ground-truth-recovery-and-lag-scatter.png")


def _plot_fig2_matrices(
    out_dir: Path,
    ch_names: list[str],
    info: mne.Info,
    res_a: dict,
    res_b: dict,
) -> None:
    """图 2：场景 A（零滞后容积传导）与场景 B（有向延迟传播）的零滞后 vs 滞后解耦矩阵对比。"""
    order, ordered_names, _ = core.sort_channels_anatomically(ch_names, info)
    n_ch = len(order)

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.6), facecolor="white")

    panels = [
        (0, "场景 A（额叶零滞后容积传导）", res_a),
        (1, "场景 B（Oz → P8/PO8 +35 ms 延迟传播）", res_b),
    ]
    for row, title_prefix, res in panels:
        dec = res["dec"]
        eff_zero = dec["eff_zero"][np.ix_(order, order)]
        eff_peak_sig = np.where(dec["mask_peak"], dec["eff_peak"], 0.0)[np.ix_(order, order)]
        tau_dir = np.where(
            dec["mask_directed_forward"] | dec["mask_directed_backward"],
            dec["tau_star_ms"],
            np.nan,
        )[np.ix_(order, order)]

        # 列 1：零滞后 GAL
        im0 = axes[row, 0].imshow(
            eff_zero, origin="lower", cmap="RdBu_r", vmin=-0.45, vmax=0.45, interpolation="nearest"
        )
        axes[row, 0].set_title(f"{title_prefix}\n标准零滞后效应 G(0) - 0.5", fontsize=10, fontweight="bold")
        fig.colorbar(im0, ax=axes[row, 0], fraction=0.046, pad=0.03, label="AUC - 0.5")

        # 列 2：FDR 门控 Lag-GAL 峰值效应
        im1 = axes[row, 1].imshow(
            eff_peak_sig, origin="lower", cmap="RdBu_r", vmin=-0.45, vmax=0.45, interpolation="nearest"
        )
        n_sig = int(dec["mask_peak"].sum())
        axes[row, 1].set_title(
            f"FDR 门控峰值效应 G(τ*) - 0.5\n(显著边={n_sig})", fontsize=10, fontweight="bold"
        )
        fig.colorbar(im1, ax=axes[row, 1], fraction=0.046, pad=0.03, label="AUC - 0.5")

        # 列 3：显著有向延迟传播滞后矩阵 τ* (ms)
        cmap_tau = plt.cm.coolwarm.copy()
        cmap_tau.set_bad(color="#f1f5f9")
        im2 = axes[row, 2].imshow(
            tau_dir, origin="lower", cmap=cmap_tau, vmin=-55, vmax=55, interpolation="nearest"
        )
        n_dir = int(dec["mask_directed_forward"].sum())
        axes[row, 2].set_title(
            f"有向延迟传播滞后 τ* (ms)\n(显著正向延迟边={n_dir})", fontsize=10, fontweight="bold"
        )
        fig.colorbar(im2, ax=axes[row, 2], fraction=0.046, pad=0.03, label="τ* (ms)")

        for col in range(3):
            ax = axes[row, col]
            ax.set_xticks(np.arange(n_ch))
            ax.set_xticklabels(ordered_names, rotation=90, fontsize=6.5)
            ax.set_yticks(np.arange(n_ch))
            ax.set_yticklabels(ordered_names, fontsize=6.5)
            ax.set_xlabel("目标电极 (Test)")
            if col == 0:
                ax.set_ylabel("源电极 (Train)")

    fig.suptitle(
        "容积传导与有向延迟传播解耦对比（按脑区解剖排序：枕叶 O → 颞枕 PO/P → 顶中央 CP/C → 额叶 F/FP）",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "02-zero-lag-vs-lag-resolved-matrices.png")


def _plot_fig3_polarity_and_null(
    out_dir: Path,
    ch_names: list[str],
    res_c: dict,
    res_d: dict,
) -> None:
    """图 3：场景 C 假反极性纠正（滞后调谐 + Haufe 模式对齐）与场景 D 零假设 FDR 校准。"""
    ch_idx = {name: i for i, name in enumerate(ch_names)}
    i_src, i_tgt = ch_idx["O1"], ch_idx["P7"]

    lag_c = res_c["lag_res"]
    perm_c = res_c["perm_res"]
    dec_c = res_c["dec"]
    lags_ms = lag_c["lag_times_ms"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), facecolor="white")

    # Panel A：场景 C 滞后调谐曲线（O1 -> P7 与 P7 -> O1）
    ax = axes[0]
    ax.fill_between(
        lags_ms,
        perm_c["null_ci95_low"][i_src, i_tgt],
        perm_c["null_ci95_high"][i_src, i_tgt],
        color="#cbd5e1",
        alpha=0.65,
        label="95% 置换零分布带",
    )
    ax.plot(lags_ms, lag_c["lag_gal"][i_src, i_tgt], color="#c2410c", lw=2.3, label="正向 O1 → P7")
    ax.plot(lags_ms, lag_c["lag_gal"][i_tgt, i_src], color="#1d4e89", lw=2.0, ls="--", label="反向 P7 → O1")
    ax.axhline(0.5, color="#334155", lw=1.0, ls=":")
    ax.axvline(0.0, color="#64748b", lw=1.2, ls="--", label="Δτ = 0 ms（原版 GAL）")
    tau_c = float(dec_c["tau_star_ms"][i_src, i_tgt])
    auc_c_zero = float(dec_c["auc_zero"][i_src, i_tgt])
    auc_c_peak = float(dec_c["auc_peak"][i_src, i_tgt])
    ax.axvline(tau_c, color="#c2410c", lw=1.3, ls="-.", label=f"τ* = {tau_c:+.1f} ms")
    ax.scatter([0.0], [auc_c_zero], color="#2563eb", s=65, zorder=5)
    ax.scatter([tau_c], [auc_c_peak], color="#c2410c", s=75, zorder=5)
    ax.annotate(
        f"零滞后误判反极性\nAUC={auc_c_zero:.2f}",
        xy=(0.0, auc_c_zero),
        xytext=(12, max(0.08, auc_c_zero - 0.10)),
        arrowprops=dict(arrowstyle="->", color="#2563eb", lw=1.1),
        fontsize=8.5,
        color="#1e40af",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#bfdbfe", alpha=0.92),
    )
    ax.annotate(
        f"滞后恢复同极性\nAUC={auc_c_peak:.2f}",
        xy=(tau_c, auc_c_peak),
        xytext=(max(-55, tau_c - 34), min(0.95, auc_c_peak - 0.14)),
        arrowprops=dict(arrowstyle="->", color="#c2410c", lw=1.1),
        fontsize=8.5,
        color="#9a3412",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#fed7aa", alpha=0.92),
    )
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("时间滞后 Δτ (ms)")
    ax.set_ylabel("交叉验证 ROC-AUC")
    ax.set_title("A. 场景 C 滞后调谐曲线（假反极性纠正）", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)
    ax.grid(alpha=0.25)

    # Panel B：场景 C Haufe 前向模式对齐（0 ms 反相 vs τ* 同相）
    ax2 = axes[1]
    t_ms = lag_c["window_times_s"] * 1000.0
    a_src = lag_c["haufe_patterns"][i_src]
    a_tgt = lag_c["haufe_patterns"][i_tgt]
    a_src_n = a_src / (np.max(np.abs(a_src)) + 1e-12)
    a_tgt_n = a_tgt / (np.max(np.abs(a_tgt)) + 1e-12)
    shift = int(dec_c["tau_star_samples"][i_src, i_tgt])
    a_tgt_shifted = np.full_like(a_tgt_n, np.nan)
    if shift > 0:
        a_tgt_shifted[:-shift] = a_tgt_n[shift:]
    elif shift < 0:
        a_tgt_shifted[-shift:] = a_tgt_n[:shift]
    else:
        a_tgt_shifted[:] = a_tgt_n

    ax2.plot(t_ms, a_src_n, color="#0f172a", lw=2.3, label="源电极 O1 Haufe 模式 a(t)")
    ax2.plot(t_ms, a_tgt_n, color="#2563eb", lw=1.7, ls=":", label="目标 P7 未对齐 a(t)（反相）")
    ax2.plot(
        t_ms, a_tgt_shifted, color="#c2410c", lw=2.1, ls="--",
        label=f"目标 P7 滞后对齐 a(t+{tau_c:.1f}ms)（重合）"
    )
    ax2.axhline(0.0, color="#94a3b8", lw=0.8)
    ax2.set_xlabel("特征窗时间 t (ms)")
    ax2.set_ylabel("归一化 Haufe 前向激活模式（无量纲）")
    ax2.set_title("B. 场景 C 双电极 Haufe 前向模式滞后对齐", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    ax2.grid(alpha=0.25)

    # Panel C：场景 D 零假设校准（经验 p 值分布 + FDR vs 硬阈值对比）
    ax3 = axes[2]
    dec_d = res_d["dec"]
    perm_d = res_d["perm_res"]
    off_diag = ~np.eye(len(ch_names), dtype=bool)
    p_peak_null = perm_d["p_peak"][off_diag]
    abs_zero_null = dec_d["abs_eff_zero"][off_diag]
    n_edges = int(off_diag.sum())
    n_fdr_peak = int(dec_d["mask_peak"].sum())
    n_fdr_dir = int(dec_d["mask_directed_forward"].sum())
    n_hard_01 = int(np.sum(abs_zero_null > 0.1))

    ax3.hist(p_peak_null, bins=20, range=(0.0, 1.0), color="#64748b", alpha=0.82, edgecolor="white")
    ax3.axhline(n_edges / 20.0, color="#c2410c", lw=1.5, ls="--", label="理想均匀零分布期望")
    ax3.axvline(0.05, color="#dc2626", lw=1.2, ls=":", label="未校正 α = 0.05")
    ax3.text(
        0.96, 0.94,
        f"非对角总边数 = {n_edges}\n"
        f"FDR 峰值假阳性 = {n_fdr_peak} ({n_fdr_peak/n_edges:.2%})\n"
        f"FDR 延迟假阳性 = {n_fdr_dir} ({n_fdr_dir/n_edges:.2%})\n"
        f"原版硬阈值 |AUC-0.5|>0.1 = {n_hard_01} ({n_hard_01/n_edges:.2%})",
        transform=ax3.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffdf9", edgecolor="#cbd5e1"),
    )
    ax3.set_xlabel("峰值效应经验置换 p 值")
    ax3.set_ylabel("电极对频数")
    ax3.set_title("C. 场景 D 纯噪声零假设校准（FDR α=0.05）", fontweight="bold")
    ax3.legend(loc="lower right", fontsize=8, frameon=True, facecolor="white")
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "假反极性陷阱纠正机理与纯噪声零假设 FDR 统计校准",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    _save_fig(fig, out_dir / "03-polarity-trap-and-null-calibration.png")


def run_simulation(
    output_dir: Path | None = None,
    n_permutations: int = 500,
    seed: int = 42,
) -> dict:
    """运行完整阶段一仿真并导出 metrics.json 与 3 张静态图。"""
    out_dir = output_dir or (ROOT / "figures" / "lag-timegal-sim")
    out_dir.mkdir(parents=True, exist_ok=True)
    has_cjk_font = core.configure_chinese_font()

    info, dist_cm = make_sim_info(sfreq=SIM_PARAMS["sfreq_Hz"])
    ch_idx = {name: i for i, name in enumerate(SIM_CH_NAMES)}

    print("=== 阶段一：合成头皮 EEG 多场景真值验证 ===")
    print(
        f"Env: Python {platform.python_version()} | MNE {mne.__version__} | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | sklearn {sklearn.__version__} | "
        f"NotoCJK={has_cjk_font}"
    )

    # 1. 运行 4 个核心场景
    scenarios_eval = {}
    for sc_name, sc_seed in (
        ("A_zero_lag", seed),
        ("B_delayed", seed + 1),
        ("C_polarity_trap", seed + 2),
        ("D_null", seed + 3),
    ):
        epochs, y, sc_meta = simulate_scenario(
            sc_name,
            n_trials=SIM_PARAMS["n_trials"],
            sfreq=SIM_PARAMS["sfreq_Hz"],
            seed=sc_seed,
        )
        print(
            f"[{sc_name}] X shape={epochs.get_data().shape} (unit: V, coord: head) | "
            f"sfreq={epochs.info['sfreq']:.1f} Hz | class1={int(y.sum())}, class0={int((y==0).sum())}"
        )
        ev = evaluate_scenario(epochs, y, n_permutations=n_permutations, seed=seed)
        ev["meta"] = sc_meta
        scenarios_eval[sc_name] = ev

    # 额外在场景 A 上做一次 CSD 对照，量化短距离容积传导衰减
    epochs_a_raw, y_a, _ = simulate_scenario(
        "A_zero_lag", n_trials=SIM_PARAMS["n_trials"], sfreq=SIM_PARAMS["sfreq_Hz"], seed=seed
    )
    epochs_a_csd = mne.preprocessing.compute_current_source_density(
        epochs_a_raw, **SIM_PARAMS["csd_params"], copy=True, verbose=False
    )
    lag_a_csd = core.compute_lag_gal(
        epochs_a_csd, y_a, window=tuple(SIM_PARAMS["window_s"]),
        max_lag_ms=SIM_PARAMS["max_lag_ms"], random_state=seed, return_fold_artifacts=False,
    )
    off_diag = ~np.eye(len(SIM_CH_NAMES), dtype=bool)
    short_mask = off_diag & (dist_cm < 6.0)
    short_eff_a_avg = float(
        np.mean(np.abs(scenarios_eval["A_zero_lag"]["dec"]["eff_zero"][short_mask]))
    )
    short_eff_a_csd = float(
        np.mean(np.abs(lag_a_csd["lag_gal"][:, :, lag_a_csd["zero_lag_idx"]][short_mask] - 0.5))
    )

    # 2. 提取四场景定量指标
    dec_a = scenarios_eval["A_zero_lag"]["dec"]
    frontal = [ch_idx[c] for c in ("Fz", "FCz", "F3", "F4")]
    frontal_pairs = [(i, j) for i in frontal for j in frontal if i != j]
    a_max_abs_tau = float(max(abs(dec_a["tau_star_ms"][i, j]) for i, j in frontal_pairs))
    a_mean_abs_dla = float(np.mean([abs(dec_a["dla"][i, j]) for i, j in frontal_pairs]))
    a_false_directed = int(sum(dec_a["mask_directed_forward"][i, j] for i, j in frontal_pairs))
    a_zero_shared_recalled = int(sum(dec_a["mask_zero_lag_shared"][i, j] for i, j in frontal_pairs))

    dec_b = scenarios_eval["B_delayed"]["dec"]
    i_oz, i_p8, i_po8 = ch_idx["Oz"], ch_idx["P8"], ch_idx["PO8"]
    b_tau_fwd = float(dec_b["tau_star_ms"][i_oz, i_p8])
    b_tau_rev = float(dec_b["tau_star_ms"][i_p8, i_oz])
    b_dla_fwd = float(dec_b["dla"][i_oz, i_p8])
    b_dla_rev = float(dec_b["dla"][i_p8, i_oz])

    dec_c = scenarios_eval["C_polarity_trap"]["dec"]
    i_o1, i_p7 = ch_idx["O1"], ch_idx["P7"]

    dec_d = scenarios_eval["D_null"]["dec"]
    n_off = int(off_diag.sum())
    d_fp_peak = int(dec_d["mask_peak"].sum())
    d_fp_dir = int(dec_d["mask_directed_forward"].sum())
    d_hard_01 = int(np.sum(dec_d["abs_eff_zero"][off_diag] > 0.1))

    scenario_summary = {
        "A_zero_lag": {
            "frontal_pair_count": len(frontal_pairs),
            "zero_lag_shared_recalled": a_zero_shared_recalled,
            "false_directed_in_frontal": a_false_directed,
            "total_false_directed_whole_brain": int(dec_a["mask_directed_forward"].sum()),
            "max_abs_tau_frontal_ms": a_max_abs_tau,
            "mean_abs_dla_frontal": a_mean_abs_dla,
            "fz_fcz_auc_zero": float(dec_a["auc_zero"][ch_idx["Fz"], ch_idx["FCz"]]),
            "fz_fcz_auc_peak": float(dec_a["auc_peak"][ch_idx["Fz"], ch_idx["FCz"]]),
            "fz_fcz_tau_star_ms": float(dec_a["tau_star_ms"][ch_idx["Fz"], ch_idx["FCz"]]),
            "fz_fcz_lag_gain": float(dec_a["lag_gain"][ch_idx["Fz"], ch_idx["FCz"]]),
            "short_range_lt6cm_mean_abs_eff_avgref": short_eff_a_avg,
            "short_range_lt6cm_mean_abs_eff_csd": short_eff_a_csd,
            "csd_short_range_suppression_ratio": float(
                1.0 - short_eff_a_csd / max(short_eff_a_avg, 1e-12)
            ),
            "perm_elapsed_s": scenarios_eval["A_zero_lag"]["perm_res"]["elapsed_s"],
        },
        "B_delayed": {
            "tau_true_ms": 35.0,
            "oz_p8_tau_star_ms": b_tau_fwd,
            "p8_oz_tau_star_ms": b_tau_rev,
            "oz_p8_abs_err_ms": float(abs(b_tau_fwd - 35.0)),
            "oz_p8_auc_zero": float(dec_b["auc_zero"][i_oz, i_p8]),
            "oz_p8_auc_peak": float(dec_b["auc_peak"][i_oz, i_p8]),
            "oz_p8_lag_gain": float(dec_b["lag_gain"][i_oz, i_p8]),
            "oz_p8_dla": b_dla_fwd,
            "p8_oz_dla": b_dla_rev,
            "oz_p8_is_directed_forward": bool(dec_b["mask_directed_forward"][i_oz, i_p8]),
            "p8_oz_is_directed_backward": bool(dec_b["mask_directed_backward"][i_p8, i_oz]),
            "oz_po8_tau_star_ms": float(dec_b["tau_star_ms"][i_oz, i_po8]),
            "oz_po8_is_directed_forward": bool(dec_b["mask_directed_forward"][i_oz, i_po8]),
            "total_directed_forward_edges": int(dec_b["mask_directed_forward"].sum()),
            "bidirectional_sign_consistency": float(dec_b["bidirectional_sign_consistency"]),
            "perm_elapsed_s": scenarios_eval["B_delayed"]["perm_res"]["elapsed_s"],
        },
        "C_polarity_trap": {
            "tau_true_ms": 40.0,
            "o1_p7_tau_star_ms": float(dec_c["tau_star_ms"][i_o1, i_p7]),
            "p7_o1_tau_star_ms": float(dec_c["tau_star_ms"][i_p7, i_o1]),
            "o1_p7_abs_err_ms": float(abs(dec_c["tau_star_ms"][i_o1, i_p7] - 40.0)),
            "o1_p7_auc_zero": float(dec_c["auc_zero"][i_o1, i_p7]),
            "o1_p7_auc_peak": float(dec_c["auc_peak"][i_o1, i_p7]),
            "o1_p7_lag_gain": float(dec_c["lag_gain"][i_o1, i_p7]),
            "o1_p7_dla": float(dec_c["dla"][i_o1, i_p7]),
            "o1_p7_polarity_corrected": bool(dec_c["mask_polarity_corrected"][i_o1, i_p7]),
            "o1_p7_is_directed_forward": bool(dec_c["mask_directed_forward"][i_o1, i_p7]),
            "total_polarity_corrected_edges": int(dec_c["mask_polarity_corrected"].sum()),
            "perm_elapsed_s": scenarios_eval["C_polarity_trap"]["perm_res"]["elapsed_s"],
        },
        "D_null": {
            "total_offdiag_pairs": n_off,
            "fdr_peak_fp_count": d_fp_peak,
            "fdr_peak_fp_rate": float(d_fp_peak / n_off),
            "fdr_directed_fp_count": d_fp_dir,
            "fdr_directed_fp_rate": float(d_fp_dir / n_off),
            "mne_hard_threshold_01_fp_count": d_hard_01,
            "mne_hard_threshold_01_fp_rate": float(d_hard_01 / n_off),
            "mean_offdiag_auc_zero": float(np.mean(dec_d["auc_zero"][off_diag])),
            "mean_offdiag_auc_peak": float(np.mean(dec_d["auc_peak"][off_diag])),
            "perm_elapsed_s": scenarios_eval["D_null"]["perm_res"]["elapsed_s"],
        },
    }

    # 3. 多滞后真值扫描（用于评估滞后估计误差与图 1 散点）
    sweep_taus = [0.0, 12.0, 20.0, 28.0, 35.0, 44.0, 52.0]
    sweep_rows = []
    for idx_t, tau_t in enumerate(sweep_taus):
        ep_s, y_s, _ = simulate_scenario(
            "B_delayed",
            n_trials=SIM_PARAMS["n_trials"],
            sfreq=SIM_PARAMS["sfreq_Hz"],
            seed=seed + 100 + idx_t,
            tau_override_ms=tau_t,
        )
        lag_s = core.compute_lag_gal(
            ep_s, y_s, window=tuple(SIM_PARAMS["window_s"]),
            max_lag_ms=SIM_PARAMS["max_lag_ms"], random_state=seed,
            return_fold_artifacts=False,
        )
        dec_s = core.decompose_lag_metrics(
            lag_s["lag_gal"], lag_s["lag_times_ms"], lag_samples=lag_s["lag_samples"],
            delta0_ms=SIM_PARAMS["delta0_ms"],
        )
        sweep_rows.append(
            {
                "tau_true_ms": float(tau_t),
                "tau_hat_fwd_ms": float(dec_s["tau_star_ms"][i_oz, i_p8]),
                "tau_hat_rev_ms": float(dec_s["tau_star_ms"][i_p8, i_oz]),
                "abs_err_fwd_ms": float(abs(dec_s["tau_star_ms"][i_oz, i_p8] - tau_t)),
                "auc_zero_fwd": float(dec_s["auc_zero"][i_oz, i_p8]),
                "auc_peak_fwd": float(dec_s["auc_peak"][i_oz, i_p8]),
                "dla_fwd": float(dec_s["dla"][i_oz, i_p8]),
            }
        )

    # 4. 生成 3 张静态出版级图
    _plot_fig1_recovery_and_scatter(out_dir, sweep_rows, scenario_summary)
    _plot_fig2_matrices(
        out_dir, SIM_CH_NAMES, info, scenarios_eval["A_zero_lag"], scenarios_eval["B_delayed"]
    )
    _plot_fig3_polarity_and_null(
        out_dir, SIM_CH_NAMES, scenarios_eval["C_polarity_trap"], scenarios_eval["D_null"]
    )

    metrics = {
        "environment": {
            "python": platform.python_version(),
            "mne": mne.__version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__,
            "sklearn": sklearn.__version__,
            "chinese_font_loaded": has_cjk_font,
        },
        "params": {**SIM_PARAMS, "n_permutations": int(n_permutations), "seed": int(seed)},
        "lag_grid_ms": [float(v) for v in scenarios_eval["B_delayed"]["lag_res"]["lag_times_ms"]],
        "scenarios": scenario_summary,
        "multi_lag_sweep": sweep_rows,
        "multi_lag_mae_ms": float(np.mean([r["abs_err_fwd_ms"] for r in sweep_rows])),
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {metrics_path}")
    print(
        f"Summary -> A false_dir={a_false_directed}, B Oz->P8 tau*={b_tau_fwd:+.2f} ms "
        f"(rev {b_tau_rev:+.2f} ms), C O1->P7 zero={dec_c['auc_zero'][i_o1, i_p7]:.3f} -> "
        f"peak={dec_c['auc_peak'][i_o1, i_p7]:.3f}, D FDR_FP={d_fp_peak}/{n_off} "
        f"({d_fp_peak/n_off:.2%}), multi-lag MAE={metrics['multi_lag_mae_ms']:.2f} ms"
    )
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行阶段一合成脑电 Lag-TimeGAL 真值验证。")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures" / "lag-timegal-sim",
        help="输出目录（默认 figures/lag-timegal-sim）。",
    )
    parser.add_argument(
        "--n-permutations",
        type=int,
        default=SIM_PARAMS["n_permutations"],
        help="标签置换次数（默认 500）。",
    )
    parser.add_argument("--seed", type=int, default=SIM_PARAMS["seed"], help="随机种子（默认 42）。")
    args = parser.parse_args()
    run_simulation(output_dir=args.output_dir, n_permutations=args.n_permutations, seed=args.seed)
