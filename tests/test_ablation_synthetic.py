"""
End-to-End Synthetic Verification for Route-A Ablation, Uniform-Margin Rebuttal,
and TOPSIS Weight Sensitivity Package (LungNav v4.2).
"""
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.test_v4_pipeline_synthetic import build_synthetic_thorax_phantom
from core.ablation_engine import (
    ABLATION_ORDER,
    WEIGHT_PROFILES,
    plan_ablation_and_sensitivity,
)
from evaluation.monte_carlo_auditor import run_mc_6dof, audit_trajectory_static
from scripts.run_ablation_and_sensitivity import generate_ablation_outputs


def run_test():
    print("=== Running Route-A Ablation & Sensitivity End-to-End Synthetic Verification ===")
    rng = np.random.default_rng(2026)
    abl_rows, sens_rows = [], []

    scenarios = [
        ("synth_clean", 18.0, 0.0, 42),
        ("synth_sharp", 70.0, 0.0, 43),
        ("synth_shift", 45.0, 20.0, 44),
    ]
    for cid, nsd, sh, sd in scenarios:
        ct, tum, bon, med, abd, ves, lng, bdy, aff, sp = build_synthetic_thorax_phantom(nsd, sh, seed=sd)
        M_r2i = np.linalg.inv(aff)
        res = plan_ablation_and_sensitivity(
            ct, tum, bon, med, abd, ves, lng, bdy, aff, sp,
            max_cand_3d=1500, n_steps=140,
        )
        obs_org = (bon > 0) | (med > 0) | (abd > 0) | (ves > 0)
        obs_vit = (med > 0) | (abd > 0)
        obs_gt = res["obs_hu_gt_audit"]
        obs_dual = (obs_org | (obs_gt > 0)).astype(np.uint8)

        assert res["ablation"]["B5_EM_UAP_v42"]["idx"] == res["sensitivity"]["W0_Balanced"]["idx"], \
            "W0_Balanced must match B5_EM_UAP_v42 exactly!"

        for mkey in ABLATION_ORDER:
            mrec = res["ablation"][mkey]
            st = audit_trajectory_static(mrec["entry_ras"], mrec["target_ras"], ct, obs_org.astype(np.uint8), obs_gt, tum, M_r2i)
            mc2 = run_mc_6dof(mrec["entry_ras"], mrec["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.2, 1.0, 0.0, 200, rng)
            mc3 = run_mc_6dof(mrec["entry_ras"], mrec["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.8, 1.5, 0.0, 200, rng)
            rec = {
                "Case": cid, "Method": mkey,
                "SigmaNoiseRaw_HU": res["hu_diag"]["sigma_noise_raw_hu"],
                "TauAdapt_HU": res["hu_diag"]["tau_adapt_hu"],
                "Tier": mrec["Tier"], "Tier1_Strict": mrec["Tier1_Strict"],
                "ParetoSize": mrec["ParetoSize"],
                "Total_mm": round(mrec["Total_mm"], 2), "Lung_mm": round(mrec["Lung_mm"], 2),
                "OutPlane_deg": round(mrec["OutPlane_deg"], 2), "Pleura_deg": round(mrec["Pleura_deg"], 2),
                "EM_Z_Std": round(mrec["EM_Z_Std"], 2), "EM_PredColl_pct": round(mrec["EM_PredColl_pct"], 2),
            }
            rec.update(st)
            for k, v in mc2.items():
                rec[f"L2_{k}"] = v
            for k, v in mc3.items():
                rec[f"L3_{k}"] = v
            abl_rows.append(rec)

        for wname in WEIGHT_PROFILES:
            wrec = res["sensitivity"][wname]
            st = audit_trajectory_static(wrec["entry_ras"], wrec["target_ras"], ct, obs_org.astype(np.uint8), obs_gt, tum, M_r2i)
            mc2 = run_mc_6dof(wrec["entry_ras"], wrec["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.2, 1.0, 0.0, 200, rng)
            mc3 = run_mc_6dof(wrec["entry_ras"], wrec["target_ras"], obs_dual, obs_vit.astype(np.uint8), tum, M_r2i, 1.8, 1.5, 0.0, 200, rng)
            sens_rows.append({
                "Case": cid, "WeightProfile": wname,
                "Tier": wrec["Tier"], "ParetoSize": wrec["ParetoSize"],
                "Total_mm": round(wrec["Total_mm"], 2), "Lung_mm": round(wrec["Lung_mm"], 2),
                "OutPlane_deg": round(wrec["OutPlane_deg"], 2), "Pleura_deg": round(wrec["Pleura_deg"], 2),
                "DualSafePass": st["DualSafePass"],
                "L2_MC_Safe_pct": mc2["MC_Safe_pct"], "L3_MC_Safe_pct": mc3["MC_Safe_pct"],
            })

    with tempfile.TemporaryDirectory() as tmpd:
        generate_ablation_outputs(abl_rows, sens_rows, tmpd, cohort_tag="SYNTH_3")
        expected = [
            "ablation_detail_SYNTH_3.csv",
            "ablation_summary_SYNTH_3.csv",
            "sensitivity_detail_SYNTH_3.csv",
            "sensitivity_summary_SYNTH_3.csv",
            "Table5_Ablation_Sensitivity_SYNTH_3.tex",
            "Fig6_Ablation_Margin_Sensitivity_SYNTH_3.png",
            "Fig6_Ablation_Margin_Sensitivity_SYNTH_3.pdf",
        ]
        for ef in expected:
            fp = os.path.join(tmpd, ef)
            assert os.path.exists(fp) and os.path.getsize(fp) > 100, f"Missing output: {ef}"
        print(f"Verified all {len(expected)} output artifacts cleanly.")

    print("\n[ALL ROUTE-A TESTS PASSED] Ready for Matpool 63-case run!")


if __name__ == "__main__":
    run_test()
