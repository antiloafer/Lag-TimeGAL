"""Lag-TimeGAL 核心算法与合成真值场景单元测试（零下载、离线快速运行）。

覆盖核心算法与合成真值场景的 7 条硬性断言：
1. TemporalSmoothRidge 闭式矩阵分解置换输出与逐次重新拟合输出的最大绝对误差 < 1e-10；
2. 严格防数据泄露验证（篡改测试折数值不影响训练权重与折内归一化参数）；
3. 输入 Epochs / ndarray 不被原地修改；
4. 场景 A（零滞后容积传导）不被误判为显著有向延迟传播；
5. 场景 B（Oz -> P8，tau_true = +35 ms）被召回，滞后误差 <= 5 ms 且双向符号一致（tau*_{P8->Oz} < 0）；
6. 场景 C（零滞后假反极性陷阱）在滞后对齐后极性由负转正且增益 Δ_lag > 0；
7. 场景 D（纯噪声零假设）下经 FDR 校正的假阳性边比例 <= 0.05。

另含 sklearn / MNE LinearModel 兼容性、Haufe 双端对齐无单端偏置及精确并列秩测试。

运行：python -m unittest discover -s tests -v
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import unittest

import mne
import numpy as np
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "scripts" / "machine_learning"
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import lag_timegal_core as core  # noqa: E402

SIM_SCRIPT = ML_DIR / "lag-timegal-sim.py"
SIM_SPEC = importlib.util.spec_from_file_location("lag_timegal_sim", SIM_SCRIPT)
sim = importlib.util.module_from_spec(SIM_SPEC)
SIM_SPEC.loader.exec_module(sim)


class CoreAlgorithmTests(unittest.TestCase):
    """验证闭式置换精度、防数据泄露、不修改输入与 MNE/sklearn 兼容性。"""

    def test_closed_form_permutation_matches_bruteforce_refit_below_1e10(self):
        """硬性断言 1：闭式矩阵投影置换与逐次重训的最大绝对误差 < 1e-10（含不均衡类别）。"""
        rng = np.random.default_rng(123)
        n_trials, n_channels, n_times = 70, 5, 110
        X = rng.normal(0.0, 2e-6, size=(n_trials, n_channels, n_times))
        # 故意构造略不均衡类别（30 vs 40），验证逆频率零均值目标编码仍满足精确闭式等价
        y = np.array([0] * 30 + [1] * 40, dtype=int)
        rng.shuffle(y)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(cv.split(np.zeros(n_trials), y))

        # 先跑一次带自动 GCV 选参的 compute_lag_gal
        res = core.compute_lag_gal(
            X,
            y,
            sfreq=256.0,
            tmin=-0.1,
            window=(0.05, 0.20),
            max_lag_ms=25.0,
            cv=splits,
            random_state=42,
            return_fold_artifacts=True,
        )
        y_perms = core.generate_stratified_permutations(
            y, splits, n_permutations=12, random_state=99
        )
        fast_perm = core.fast_permutation_lag_gal(
            res, y, y_perms=y_perms, n_jobs=1, return_null_tensor=True
        )

        # 用每折、每源电极选出的完全相同 (lambda1, lambda2) 逐次从零重训并手算 sklearn roc_auc
        bf_null = np.empty_like(fast_perm["null_lag_gal"])
        shifts = res["lag_samples"]
        s0_base = res["window_start_idx"]
        s1_base = res["window_end_idx"]
        zero_idx = res["zero_lag_idx"]

        for b in range(len(y_perms)):
            yb = y_perms[b]
            fold_aucs = np.empty((len(splits), n_channels, n_channels, len(shifts)))
            for k, (tr, te) in enumerate(splits):
                fa = res["fold_artifacts"][k]
                # 按折独立 fit WithinSensorScaler
                X_tr_zero = np.empty((n_channels, len(tr), s1_base - s0_base))
                X_te_all = np.empty((n_channels, len(shifts), len(te), s1_base - s0_base))
                for l_idx, sh in enumerate(shifts):
                    sc = core.WithinSensorScaler().fit(X[tr, :, s0_base + sh : s1_base + sh])
                    X_te_all[:, l_idx] = np.transpose(
                        sc.transform(X[te, :, s0_base + sh : s1_base + sh]), (1, 0, 2)
                    )
                    if l_idx == zero_idx:
                        X_tr_zero[:] = np.transpose(
                            sc.transform(X[tr, :, s0_base + sh : s1_base + sh]), (1, 0, 2)
                        )
                for i in range(n_channels):
                    est = core.TemporalSmoothRidge(
                        lambda1=float(fa["lambda1_selected"][i]),
                        lambda2=float(fa["lambda2_selected"][i]),
                    )
                    est.fit(X_tr_zero[i], yb[tr])
                    for j in range(n_channels):
                        for l_idx in range(len(shifts)):
                            scores = est.decision_function(X_te_all[j, l_idx])
                            fold_aucs[k, i, j, l_idx] = roc_auc_score(yb[te], scores)
            bf_null[b] = fold_aucs.mean(axis=0)

        max_err = float(np.max(np.abs(fast_perm["null_lag_gal"] - bf_null)))
        self.assertLess(max_err, 1e-10, f"闭式置换与逐次重训最大误差超限：{max_err}")

    def test_strict_leak_free_cross_validation_and_scaling(self):
        """硬性断言 2：篡改测试折数值绝不影响训练权重、GCV 超参及折内标准化参数。"""
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 3e-6, size=(60, 4, 100))
        y = np.tile([0, 1], 30).astype(int)
        tr = np.arange(0, 48)
        te = np.arange(48, 60)
        single_split = [(tr, te)]

        X_corrupted = X.copy()
        X_corrupted[te] = X_corrupted[te] * 1e6 + 50.0  # 极端污染测试折

        res_clean = core.compute_lag_gal(
            X, y, sfreq=256.0, tmin=-0.1, window=(0.05, 0.18), max_lag_ms=20.0,
            cv=single_split, return_fold_artifacts=True,
        )
        res_corrupt = core.compute_lag_gal(
            X_corrupted, y, sfreq=256.0, tmin=-0.1, window=(0.05, 0.18), max_lag_ms=20.0,
            cv=single_split, return_fold_artifacts=True,
        )

        np.testing.assert_array_equal(res_clean["fold_weights"], res_corrupt["fold_weights"])
        np.testing.assert_array_equal(res_clean["selected_lambda1"], res_corrupt["selected_lambda1"])
        np.testing.assert_array_equal(res_clean["selected_lambda2"], res_corrupt["selected_lambda2"])
        np.testing.assert_array_equal(
            res_clean["fold_artifacts"][0]["scaler_means"],
            res_corrupt["fold_artifacts"][0]["scaler_means"],
        )
        np.testing.assert_array_equal(
            res_clean["fold_artifacts"][0]["scaler_scales"],
            res_corrupt["fold_artifacts"][0]["scaler_scales"],
        )
        np.testing.assert_array_equal(
            res_clean["fold_artifacts"][0]["P_tr"],
            res_corrupt["fold_artifacts"][0]["P_tr"],
        )

    def test_inputs_epochs_and_ndarray_are_never_mutated(self):
        """硬性断言 3：输入 mne.Epochs 与 numpy.ndarray 均不被原地修改。"""
        epochs, y, _ = sim.simulate_scenario("A_zero_lag", n_trials=40, seed=11)
        ep_data_before = epochs.get_data(copy=True)
        y_before = y.copy()

        res_ep = core.compute_lag_gal(
            epochs, y, window=(0.05, 0.25), max_lag_ms=20.0,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            lambda1=1.0, lambda2=1.0, return_fold_artifacts=True,
        )
        _ = core.fast_permutation_lag_gal(res_ep, y, n_permutations=10, random_state=42, n_jobs=1)

        np.testing.assert_array_equal(epochs.get_data(copy=True), ep_data_before)
        np.testing.assert_array_equal(y, y_before)

        # 同时测试 ndarray 与 WithinSensorScaler 不修改输入
        arr = ep_data_before.copy()
        arr_ref = arr.copy()
        scaler = core.WithinSensorScaler().fit(arr)
        transformed = scaler.transform(arr)
        self.assertFalse(np.shares_memory(transformed, arr))
        np.testing.assert_array_equal(arr, arr_ref)

        _ = core.compute_lag_gal(
            arr, y, sfreq=epochs.info["sfreq"], tmin=epochs.tmin,
            window=(0.05, 0.25), max_lag_ms=20.0,
            cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
            lambda1=1.0, lambda2=1.0, return_fold_artifacts=False,
        )
        np.testing.assert_array_equal(arr, arr_ref)

    def test_sklearn_linearmodel_compatibility_and_tie_roc_auc(self):
        """验证 TemporalSmoothRidge 与 MNE LinearModel 兼容、以及并列得分 ROC-AUC 精确性。"""
        rng = np.random.default_rng(42)
        X = rng.normal(0, 1.0, size=(50, 25))
        y = np.array([0] * 25 + [1] * 25)
        est = clone(core.TemporalSmoothRidge(lambda1=0.5, lambda2=5.0))
        lm = mne.decoding.LinearModel(est).fit(X, y)
        np.testing.assert_allclose(lm.patterns_, lm.model_.haufe_pattern_, atol=1e-12)
        preds = lm.predict(X)
        self.assertEqual(preds.shape, y.shape)

        # 含并列得分的向量化 ROC-AUC 精确性
        scores_ties = np.array([[0.0, 0.0, 1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        y_bin = np.array([0, 1, 0, 1, 0, 1])
        aucs = core.vectorized_roc_auc(scores_ties, y_bin)
        for row in range(2):
            self.assertAlmostEqual(aucs[row], roc_auc_score(y_bin, scores_ties[row]), places=14)

    def test_haufe_bi_timegal_removes_one_sided_bias(self):
        """验证双端几何平均 Haufe 张量在目标电极无激活时输出为 0（消除单端偏置）。"""
        C, L, n_lags = 3, 20, 5
        lag_gal = np.full((C, C, n_lags), 0.5)
        lag_gal[0, 1, 3] = 0.90  # shift = +1
        lag_gal[0, 2, 2] = 0.90  # shift = 0
        tau_samples = np.zeros((C, C), dtype=int)
        tau_samples[0, 1] = 1
        best_idx = np.full((C, C), 2, dtype=int)
        best_idx[0, 1] = 3
        mask_peak = np.zeros((C, C), dtype=bool)
        mask_peak[0, 1] = True
        mask_peak[0, 2] = True

        patterns = np.zeros((C, L))
        patterns[0, 5] = 1.0  # 源电极在 t=5 有脉冲
        patterns[1, 6] = 1.0  # 目标电极 1 在 t=6 (=5+1) 有脉冲 -> 应精确点亮 t=5
        # 目标电极 2 全 0（无信息）-> 即使 mask_peak=True，双端几何平均也应全 0

        bi = core.compute_haufe_bi_timegal(
            lag_gal, tau_samples, mask_peak, patterns, best_lag_idx=best_idx
        )
        tensor = bi["lag_timegal"]
        self.assertAlmostEqual(tensor[0, 1, 5], 0.40, places=6)
        self.assertAlmostEqual(np.sum(np.abs(tensor[0, 1])) - abs(tensor[0, 1, 5]), 0.0, places=12)
        self.assertAlmostEqual(np.max(np.abs(tensor[0, 2])), 0.0, places=12)

    def test_debiased_effects_and_bidirectional_gating(self):
        """验证去偏效应量消除零假设极值偏置，且双向一致性门控能剔除单向/同号矛盾边并区分正反极性。"""
        lags_ms = np.array([-40.0, -20.0, 0.0, 20.0, 40.0])
        shifts = np.array([-2, -1, 0, 1, 2])
        G = np.full((4, 4, 5), 0.5)
        # 边 0 -> 1：同极性真双向一致（+40 ms，反向 -40 ms，且反向也显著）
        G[0, 1, 4] = 0.88
        G[1, 0, 0] = 0.86
        # 边 0 -> 2：反极性真双向一致（+20 ms，反向 -20 ms，但反向受目标端噪声限制未过 FDR）
        G[0, 2, 3] = 0.15
        G[2, 0, 1] = 0.38
        # 边 0 -> 3：单向同号矛盾（+40 ms，但反向 3 -> 0 也是 +20 ms，不应通过双向门控！）
        G[0, 3, 4] = 0.85
        G[3, 0, 3] = 0.82

        p_peak = np.full((4, 4), 0.5)
        p_lag = np.full((4, 4), 0.5)
        for i, j in ((0, 1), (1, 0), (0, 2), (0, 3), (3, 0)):
            p_peak[i, j] = 1e-4
            p_lag[i, j] = 1e-4

        null_peak_mean = np.full((4, 4), 0.08)
        null_zero_mean = np.full((4, 4), 0.03)
        null_lag_gain_mean = np.full((4, 4), 0.05)

        dec = core.decompose_lag_metrics(
            G,
            lags_ms,
            lag_samples=shifts,
            p_peak=p_peak,
            p_lag=p_lag,
            delta0_ms=8.0,
            alpha=0.05,
            null_peak_mean=null_peak_mean,
            null_zero_mean=null_zero_mean,
            null_lag_gain_mean=null_lag_gain_mean,
            bidir_tol_ms=20.0,
            require_bidirectional=True,
        )

        # 单向门控保留全部 3 条，双向滞后一致性门控保留 0->1 与 0->2、剔除同号矛盾的 0->3；
        # 更严苛的互为 FDR 交集仅保留双向均过 FDR 的 0->1。
        self.assertTrue(dec["mask_directed_unidir"][0, 1])
        self.assertTrue(dec["mask_directed_unidir"][0, 2])
        self.assertTrue(dec["mask_directed_unidir"][0, 3])
        self.assertTrue(dec["mask_directed_bidir"][0, 1])
        self.assertTrue(dec["mask_directed_bidir"][0, 2])
        self.assertFalse(dec["mask_directed_bidir"][0, 3])
        self.assertFalse(dec["mask_directed_forward"][0, 3])
        self.assertTrue(dec["mask_directed_mutual_fdr"][0, 1])
        self.assertFalse(dec["mask_directed_mutual_fdr"][0, 2])

        # 正/反极性拆解：0->1 为同极性正向，0->2 为反极性负向
        self.assertTrue(dec["mask_directed_positive"][0, 1])
        self.assertFalse(dec["mask_directed_negative"][0, 1])
        self.assertFalse(dec["mask_directed_positive"][0, 2])
        self.assertTrue(dec["mask_directed_negative"][0, 2])

        # 去偏效应量精确等于 obs - null_mean
        self.assertAlmostEqual(dec["debiased_abs_eff_peak"][0, 1], 0.38 - 0.08, places=12)
        self.assertAlmostEqual(dec["debiased_lag_gain"][0, 1], 0.38 - 0.05, places=12)
        self.assertAlmostEqual(dec["bidirectional_sign_consistency"], 1.0, places=12)


class SyntheticScenarioTests(unittest.TestCase):
    """覆盖阶段一 4 个合成真值场景的硬性验收断言（使用 B=200 加速单元测试）。"""

    N_PERMS = 200

    def test_scenario_a_zero_lag_volume_conduction_not_misclassified(self):
        """硬性断言 4：场景 A 零滞后容积传导不被误判为显著有向延迟传播。"""
        epochs, y, _ = sim.simulate_scenario("A_zero_lag", n_trials=200, seed=42)
        ev = sim.evaluate_scenario(epochs, y, n_permutations=self.N_PERMS, seed=42)
        dec = ev["dec"]
        ch_idx = {name: i for i, name in enumerate(epochs.ch_names)}
        frontal = [ch_idx[c] for c in ("Fz", "FCz", "F3", "F4")]

        for i in frontal:
            for j in frontal:
                if i == j:
                    continue
                self.assertTrue(
                    dec["mask_peak"][i, j],
                    f"额叶零滞后容积传导对 ({epochs.ch_names[i]}, {epochs.ch_names[j]}) 应被检测为显著共享边。",
                )
                self.assertFalse(
                    dec["mask_directed_forward"][i, j],
                    f"场景 A 零滞后对 ({epochs.ch_names[i]} -> {epochs.ch_names[j]}) 不应误判为有向延迟传播！",
                )
                self.assertLessEqual(abs(dec["tau_star_ms"][i, j]), 8.0)

    def test_scenario_b_directed_delayed_propagation_and_bidirectional_sign(self):
        """硬性断言 5：场景 B (Oz -> P8, +35 ms) 被召回、滞后误差 <= 5 ms、反向符号一致。"""
        epochs, y, _ = sim.simulate_scenario("B_delayed", n_trials=200, seed=43)
        ev = sim.evaluate_scenario(epochs, y, n_permutations=self.N_PERMS, seed=42)
        dec = ev["dec"]
        ch_idx = {name: i for i, name in enumerate(epochs.ch_names)}
        i_oz, i_p8 = ch_idx["Oz"], ch_idx["P8"]

        self.assertTrue(dec["mask_directed_forward"][i_oz, i_p8], "Oz -> P8 应被识别为显著有向延迟传播。")
        self.assertLessEqual(
            abs(dec["tau_star_ms"][i_oz, i_p8] - 35.0),
            5.0,
            f"Oz -> P8 滞后误差超限：tau*={dec['tau_star_ms'][i_oz, i_p8]:.2f} ms",
        )
        self.assertGreater(dec["dla"][i_oz, i_p8], 0.0)
        # 双向符号一致性检验：P8 -> Oz 必须为负滞后
        self.assertLess(dec["tau_star_ms"][i_p8, i_oz], 0.0)
        self.assertLessEqual(abs(dec["tau_star_ms"][i_p8, i_oz] + 35.0), 5.0)

    def test_scenario_c_polarity_trap_corrected_with_positive_lag_gain(self):
        """硬性断言 6：场景 C 零滞后假反极性在滞后对齐后由负转正且 Δ_lag > 0。"""
        epochs, y, _ = sim.simulate_scenario("C_polarity_trap", n_trials=200, seed=44)
        ev = sim.evaluate_scenario(epochs, y, n_permutations=self.N_PERMS, seed=42)
        dec = ev["dec"]
        ch_idx = {name: i for i, name in enumerate(epochs.ch_names)}
        i_o1, i_p7 = ch_idx["O1"], ch_idx["P7"]

        self.assertLess(dec["auc_zero"][i_o1, i_p7], 0.5, "零滞后 GAL 应误判为反极性 (AUC < 0.5)。")
        self.assertGreater(dec["auc_peak"][i_o1, i_p7], 0.7, "滞后对齐后应恢复为强同极性正向 AUC。")
        self.assertGreater(dec["lag_gain"][i_o1, i_p7], 0.05)
        self.assertTrue(dec["mask_polarity_corrected"][i_o1, i_p7])
        self.assertLessEqual(abs(dec["tau_star_ms"][i_o1, i_p7] - 40.0), 5.0)

    def test_scenario_d_null_fdr_false_positive_rate_controlled(self):
        """硬性断言 7：场景 D 纯噪声零假设下 FDR 校正后假阳性边比例 <= 0.05，且去偏效应均值近 0。"""
        epochs, y, _ = sim.simulate_scenario("D_null", n_trials=200, seed=45)
        ev = sim.evaluate_scenario(epochs, y, n_permutations=self.N_PERMS, seed=42)
        dec = ev["dec"]
        perm = ev["perm_res"]
        n_off = len(epochs.ch_names) * (len(epochs.ch_names) - 1)
        fp_rate_peak = float(dec["mask_peak"].sum()) / float(n_off)
        fp_rate_dir = float(dec["mask_directed_forward"].sum()) / float(n_off)

        self.assertLessEqual(fp_rate_peak, 0.05, f"零假设 FDR 峰值假阳性比例超限：{fp_rate_peak:.4f}")
        self.assertLessEqual(fp_rate_dir, 0.05, f"零假设 FDR 延迟假阳性比例超限：{fp_rate_dir:.4f}")

        # 校验去偏极值效应量在纯噪声下均值为 ~0（有效消除多滞后寻峰正偏置）
        off = ~np.eye(len(epochs.ch_names), dtype=bool)
        dec_deb = core.decompose_lag_metrics(
            ev["lag_res"]["lag_gal"],
            ev["lag_res"]["lag_times_ms"],
            lag_samples=ev["lag_res"]["lag_samples"],
            p_peak=perm["p_peak"],
            p_lag=perm["p_lag"],
            p_zero=perm["p_zero"],
            null_peak_mean=perm["null_peak_mean"],
            null_zero_mean=perm["null_zero_mean"],
            null_lag_gain_mean=perm["null_lag_gain_mean"],
            require_bidirectional=True,
        )
        raw_mean = float(np.mean(dec_deb["abs_eff_peak"][off]))
        debiased_mean = float(np.mean(dec_deb["debiased_abs_eff_peak"][off]))
        self.assertGreater(raw_mean, 0.05)  # 未去偏前存在明显极值正偏置
        self.assertLess(abs(debiased_mean), 0.02)  # 去偏后均值归零

        # 校验基线空间相关辅助函数不修改输入且处于 [0, 1]
        ep_before = epochs.get_data(copy=True)
        dist_cm, _ = core.compute_geodesic_distance_matrix(epochs.info)
        base_corr = core.compute_baseline_spatial_correlation(epochs, dist_cm)
        self.assertGreater(base_corr["short_lt6cm_abs_r"], base_corr["long_ge10cm_abs_r"])
        np.testing.assert_array_equal(epochs.get_data(copy=True), ep_before)


if __name__ == "__main__":
    unittest.main()
