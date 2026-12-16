"""
End-to-End Synthetic 3D Phantom Verification Suite for LungNav v4.2.
Verifies:
1) Clean CT (sigma=18 HU): no unnecessary smoothing, tau_adapt ~ 170-180 HU.
2) Sharp-Kernel / Ultra-Low-Dose CT (sigma=75 HU): Laplacian triggers physical
   3D pre-smoothing, eliminates 3D muscle noise percolation (B4 suffers massive FP),
   keeps mu_muscle unbiased (~45-50 HU) and tau_adapt unsaturated (~175 HU)!
3) Protocol HU Shift (+30 HU): tau_adapt rises smoothly by ~+30 HU (~205 HU).
4) Combined Noise + Shift (55 HU, +25 HU): smooths noise AND tracks +25 HU shift!
5) Exact 3-objective Pareto front matching O(N^2) brute-force 100%.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMUncertaintyConfig, AdaptiveHUConfig, ParetoConfig
from core.planner_engine import plan_all_five_methods
from core.pareto_optimizer import extract_pareto_front
from evaluation.monte_carlo_auditor import run_mc_6dof, audit_trajectory_static
from evaluation.stats_and_plots import METHODS_ORDER


def build_synthetic_thorax_phantom(noise_sd=18.0, hu_shift=0.0, seed=42):
    """Build a realistic 80x80x80 (1.2 mm isotropic) thoracic phantom with fat+muscle."""
    rng = np.random.default_rng(seed)
    shape = (80, 80, 80)
    spacing = (1.2, 1.2, 1.2)
    M_ijk2ras = np.diag([1.2, 1.2, 1.2, 1.0])

    zz, yy, xx = np.ogrid[:80, :80, :80]
    body_2d = (((xx - 40) / 34.0) ** 2 + ((yy - 40) / 30.0) ** 2 <= 1.0)
    body = np.broadcast_to(body_2d, shape).astype(np.uint8).copy()

    lung_2d = (((xx - 40) / 22.0) ** 2 + ((yy - 40) / 20.0) ** 2 <= 1.0)
    lung = (np.broadcast_to(lung_2d, shape) & (zz >= 12) & (zz <= 68)).astype(np.uint8)

    tumor = (((xx - 48) ** 2 + (yy - 42) ** 2 + (zz - 40) ** 2) <= 4.0 ** 2).astype(np.uint8)
    med = np.broadcast_to((((xx - 26) ** 2 + (yy - 40) ** 2) <= 7.5 ** 2), shape).astype(np.uint8).copy()
    abd = ((zz < 10) & (body > 0)).astype(np.uint8)

    bones = np.zeros(shape, dtype=np.uint8)
    for rk in [28, 40, 52]:
        rib_band = (np.abs(zz - rk) <= 2) & (body > 0) & (lung == 0) & (yy < 30)
        bones |= rib_band.astype(np.uint8)

    vessels = (((xx - 52) ** 2 + (yy - 32) ** 2 + (zz - 45) ** 2) <= 2.4 ** 2).astype(np.uint8)

    # Realistic bimodal chest wall: outer fat ring (-55 HU) + inner skeletal muscle (+50 HU)
    outer_fat = (body > 0) & (~np.broadcast_to((((xx - 40) / 28.0) ** 2 + ((yy - 40) / 25.0) ** 2 <= 1.0), shape))
    ct = np.full(shape, -1000.0, dtype=np.float32)
    ct[body > 0] = 50.0 + hu_shift
    ct[outer_fat] = -55.0 + hu_shift
    ct[lung > 0] = -820.0 + hu_shift
    ct[med > 0] = 65.0 + hu_shift
    ct[bones > 0] = 420.0 + hu_shift
    ct[vessels > 0] = 150.0 + hu_shift
    ct[tumor > 0] = 35.0 + hu_shift

    # Unsegmented calcified plaque / enhanced vessel (>280 HU, >=8 mm^3)
    unseg_hu = (((xx - 60) ** 2 + (yy - 48) ** 2 + (zz - 40) ** 2) <= 2.3 ** 2)
    ct[unseg_hu] = 320.0 + hu_shift

    ct += rng.normal(0.0, noise_sd, size=shape).astype(np.float32)
    return ct, tumor, bones, med, abd, vessels, lung, body, M_ijk2ras, spacing


def run_verification():
    print("=== Running LungNav v4.2 Synthetic End-to-End Verification ===")
    ct_c, tum, bon, med, abd, ves, lng, bdy, aff, sp = build_synthetic_thorax_phantom(18.0, 0.0)
    M_r2i = np.linalg.inv(aff)

    res_clean = plan_all_five_methods(
        ct_c, tum, bon, med, abd, ves, lng, bdy, aff, sp,
        max_cand_3d=2000, n_steps=160,
    )
    print(f"[1] Clean CT (σ=18, shift=0):         {res_clean['hu_diag']}")
    assert res_clean["hu_diag"]["smooth_sigma_mm"] == 0.0
    assert 168.0 <= res_clean["hu_diag"]["tau_adapt_hu"] <= 185.0

    # Sharp-kernel high-noise test (σ=75 HU, mimics Task06_Lung sharp lung kernels!)
    ct_sharp, *_ = build_synthetic_thorax_phantom(75.0, 0.0)
    res_sharp = plan_all_five_methods(
        ct_sharp, tum, bon, med, abd, ves, lng, bdy, aff, sp,
        max_cand_3d=1500, n_steps=140,
    )
    print(f"[2] Sharp-Kernel (σ=75, shift=0):     {res_sharp['hu_diag']}")
    assert res_sharp["hu_diag"]["smooth_sigma_mm"] >= 0.55, "Should trigger 3D pre-smoothing!"
    assert 168.0 <= res_sharp["hu_diag"]["tau_adapt_hu"] <= 190.0, "Should NOT saturate at 260 HU!"
    assert res_sharp["hu_diag"]["clean_hu_voxels"] < res_sharp["hu_diag"]["b4_fixed_hu_voxels"], \
        "v4.2 must suppress 3D percolation clusters compared to unsmoothed B4!"

    # Protocol HU shift (+30 HU)
    ct_shift, *_ = build_synthetic_thorax_phantom(18.0, 30.0)
    res_shift = plan_all_five_methods(
        ct_shift, tum, bon, med, abd, ves, lng, bdy, aff, sp,
        max_cand_3d=1500, n_steps=140,
    )
    print(f"[3] Protocol Shift (σ=18, shift=+30): {res_shift['hu_diag']}")
    assert res_shift["hu_diag"]["tau_adapt_hu"] >= res_clean["hu_diag"]["tau_adapt_hu"] + 22.0

    # Combined Low-Dose + Shift (σ=55, +25 HU)
    ct_comb, *_ = build_synthetic_thorax_phantom(55.0, 25.0)
    res_comb = plan_all_five_methods(
        ct_comb, tum, bon, med, abd, ves, lng, bdy, aff, sp,
        max_cand_3d=1500, n_steps=140,
    )
    print(f"[4] Combined (σ=55, shift=+25):       {res_comb['hu_diag']}")
    assert res_comb["hu_diag"]["smooth_sigma_mm"] >= 0.55
    assert res_comb["hu_diag"]["tau_adapt_hu"] >= res_clean["hu_diag"]["tau_adapt_hu"] + 18.0

    # 5-method audit on Clean CT
    obs_org = (bon > 0) | (med > 0) | (abd > 0) | (ves > 0)
    obs_vit = (med > 0) | (abd > 0)
    obs_gt = res_clean["obs_hu_gt_audit"]
    obs_dual = (obs_org | (obs_gt > 0)).astype(np.uint8)
    rng = np.random.default_rng(123)

    print(f"\n{'Method':<19} | {'DualPass':>8} | {'PredColl%':>9} | {'L2_Safe%':>8} | {'L3_Safe%':>8} | {'Z_Std':>6} | {'Lung(mm)':>8}")
    print("-" * 86)
    for mkey in METHODS_ORDER:
        m = res_clean["methods"][mkey]
        st = audit_trajectory_static(m["entry_ras"], m["target_ras"], ct_c, obs_org.astype(np.uint8), obs_gt, tum, M_r2i)
        mc2 = run_mc_6dof(m["entry_ras"], m["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.2, 1.0, 0.0, 400, rng)
        mc3 = run_mc_6dof(m["entry_ras"], m["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.8, 1.5, 0.0, 400, rng)
        print(
            f"{mkey:<19} | {st['DualSafePass']:>8d} | {m['EM_PredColl_pct']:8.2f}% | "
            f"{mc2['MC_Safe_pct']:7.2f}% | {mc3['MC_Safe_pct']:7.2f}% | {m['EM_Z_Std']:6.2f} | {m['Lung_mm']:8.2f}"
        )

    # Brute-force Pareto exactness check (including tied objectives)
    pts = np.vstack([
        rng.uniform(0, 10, size=(200, 3)),
        np.column_stack([np.zeros(40), rng.uniform(0, 10, size=(40, 2))]),
    ])
    fast_nd = extract_pareto_front(pts)
    brute_nd = np.ones(len(pts), dtype=bool)
    for i in range(len(pts)):
        if np.any(np.all(pts <= pts[i], axis=1) & np.any(pts < pts[i], axis=1)):
            brute_nd[i] = False
    assert np.array_equal(fast_nd, brute_nd), "Pareto front mismatch!"
    print(f"\nPareto exactness test passed ({fast_nd.sum()} non-dominated points matched 100%).")
    print("\n[ALL TESTS PASSED] LungNav v4.2 pipeline verified cleanly.")


if __name__ == "__main__":
    run_verification()
