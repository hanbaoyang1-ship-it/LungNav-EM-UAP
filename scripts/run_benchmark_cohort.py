"""
Main Benchmark Runner for LungNav v4.2 (Supports BOTH Internal MSD Task06_Lung
63 cases AND External Validation Cohorts such as NSCLC-Radiomics / LIDC-IDRI).
"""
import os
import sys
import gc
import glob
import time
import argparse
import numpy as np
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMUncertaintyConfig, AdaptiveHUConfig, ParetoConfig
from core.planner_engine import plan_all_five_methods
from evaluation.monte_carlo_auditor import run_mc_6dof, audit_trajectory_static
from evaluation.stats_and_plots import (
    METHODS_ORDER,
    save_csv,
    generate_benchmark_report,
    plot_sample_pareto_front,
)


def load_mask_kji(path: str, fallback_shape):
    if not os.path.exists(path):
        return np.zeros(fallback_shape, dtype=np.uint8)
    arr = nib.load(path).get_fdata()
    return (np.transpose(arr, (2, 1, 0)) > 0.5).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description="LungNav v4.2 Five-Method Benchmark")
    parser.add_argument("--images_dir", default="/mnt/Task06_Lung/imagesTr")
    parser.add_argument("--labels_dir", default="/mnt/Task06_Lung/labelsTr")
    parser.add_argument("--seg_root", default="/mnt/lung_nav/output")
    parser.add_argument("--out_dir", default="/mnt/lung_nav/v42_journal_results/msd63")
    parser.add_argument("--cohort_tag", default="MSD_63")
    parser.add_argument("--n_mc", type=int, default=400)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    em_cfg = EMUncertaintyConfig()
    hu_cfg = AdaptiveHUConfig()
    pareto_cfg = ParetoConfig()

    ct_files = sorted([
        f for f in glob.glob(os.path.join(args.images_dir, "*.nii.gz"))
        if not os.path.basename(f).startswith("._")
    ])
    print(f"=== LungNav v4.2 Benchmark [{args.cohort_tag}] | Found {len(ct_files)} CT scans ===", flush=True)

    detail_rows = []
    traj_rows = []
    hu_diag_rows = []
    failed = []
    t_all = time.time()

    for idx, ct_path in enumerate(ct_files, 1):
        case_id = os.path.basename(ct_path).replace(".nii.gz", "")
        lbl_path = os.path.join(args.labels_dir, f"{case_id}.nii.gz")
        mdir = os.path.join(args.seg_root, case_id, "merged_for_planning")
        if not os.path.exists(mdir):
            mdir = os.path.join(args.seg_root, case_id)

        if not (os.path.exists(lbl_path) and os.path.exists(os.path.join(mdir, "obs_bones.nii.gz"))):
            print(f"[{idx:02d}/{len(ct_files)}] [SKIP] {case_id} missing label or masks", flush=True)
            continue

        t0 = time.time()
        try:
            ct_nii = nib.load(ct_path)
            M_ijk2ras = ct_nii.affine.astype(np.float64)
            M_ras2ijk = np.linalg.inv(M_ijk2ras)
            spacing_xyz = tuple(float(s) for s in ct_nii.header.get_zooms()[:3])
            ct_kji = np.transpose(ct_nii.get_fdata(dtype=np.float32), (2, 1, 0))

            tumor_kji = load_mask_kji(lbl_path, ct_kji.shape)
            bones_kji = load_mask_kji(os.path.join(mdir, "obs_bones.nii.gz"), ct_kji.shape)
            med_kji = load_mask_kji(os.path.join(mdir, "obs_mediastinum.nii.gz"), ct_kji.shape)
            abd_kji = load_mask_kji(os.path.join(mdir, "obs_abdomen.nii.gz"), ct_kji.shape)
            vessels_kji = load_mask_kji(os.path.join(mdir, "obs_lung_vessels.nii.gz"), ct_kji.shape)
            lung_kji = load_mask_kji(os.path.join(mdir, "lung_parenchyma.nii.gz"), ct_kji.shape)
            body_kji = load_mask_kji(os.path.join(mdir, "body_trunc.nii.gz"), ct_kji.shape)

            res = plan_all_five_methods(
                ct_kji, tumor_kji, bones_kji, med_kji, abd_kji, vessels_kji, lung_kji, body_kji,
                M_ijk2ras, spacing_xyz, em_cfg=em_cfg, hu_cfg=hu_cfg, pareto_cfg=pareto_cfg,
            )

            hd = {"Case": case_id, "TumorVol_cm3": round(res["tumor_vol_cm3"], 2)}
            hd.update(res["hu_diag"])
            hu_diag_rows.append(hd)

            if idx <= 3 or case_id in ("lung_006", "lung_037", "lung_069", "lung_086"):
                plot_sample_pareto_front(
                    res["pareto"]["pareto_objs"], res["pareto"]["knee_pf_pos"],
                    case_id, os.path.join(args.out_dir, f"pareto_{case_id}.png")
                )

            # Method-agnostic physical GT audit mask (fixed 180 HU, >=8 mm^3, mild percolation suppression)
            obs_organs = (bones_kji > 0) | (med_kji > 0) | (abd_kji > 0) | (vessels_kji > 0)
            obs_vital = (med_kji > 0) | (abd_kji > 0)
            obs_gt_hu = res["obs_hu_gt_audit"]
            obs_dual_audit = (obs_organs | (obs_gt_hu > 0)).astype(np.uint8)

            row_by_m = {}
            for mkey in METHODS_ORDER:
                mrec = res["methods"][mkey]
                pe = mrec["entry_ras"]
                pt = mrec["target_ras"]

                st_aud = audit_trajectory_static(
                    pe, pt, ct_kji, obs_organs.astype(np.uint8), obs_gt_hu, tumor_kji, M_ras2ijk
                )
                mc_l2 = run_mc_6dof(
                    pe, pt, obs_dual_audit, obs_vital.astype(np.uint8), tumor_kji, M_ras2ijk,
                    sigma_p_mm=1.2, sigma_deg=1.0, sigma_z_mm=0.0, n_mc=args.n_mc, rng=rng
                )
                mc_l3 = run_mc_6dof(
                    pe, pt, obs_dual_audit, obs_vital.astype(np.uint8), tumor_kji, M_ras2ijk,
                    sigma_p_mm=1.8, sigma_deg=1.5, sigma_z_mm=0.0, n_mc=args.n_mc, rng=rng
                )

                rec = {
                    "Case": case_id,
                    "TumorVol_cm3": round(res["tumor_vol_cm3"], 2),
                    "Method": mkey,
                    "SigmaNoiseRaw_HU": res["hu_diag"]["sigma_noise_raw_hu"],
                    "SmoothSigma_mm": res["hu_diag"]["smooth_sigma_mm"],
                    "MuMuscle_HU": res["hu_diag"]["mu_muscle_hu"],
                    "TauAdapt_HU": res["hu_diag"]["tau_adapt_hu"],
                    "B5_Tier": mrec["B5_Tier"],
                    "ParetoSize": mrec["ParetoSize"],
                    "Total_mm": round(mrec["Total_mm"], 2),
                    "Lung_mm": round(mrec["Lung_mm"], 2),
                    "MinBone_mm": round(mrec["MinBone_mm"], 2),
                    "MinMed_mm": round(mrec["MinMed_mm"], 2),
                    "MinVes_mm": round(mrec["MinVes_mm"], 2),
                    "MinHU_Adp_mm": round(mrec["MinHU_Adp_mm"], 2),
                    "OutPlane_deg": round(mrec["OutPlane_deg"], 2),
                    "Pleura_deg": round(mrec["Pleura_deg"], 2),
                    "EM_Z_Vital": round(mrec["EM_Z_Vital"], 2),
                    "EM_Z_Std": round(mrec["EM_Z_Std"], 2),
                    "EM_PredColl_pct": round(mrec["EM_PredColl_pct"], 2),
                    "PlanTime_s": round(mrec["PlanTime_s"], 2),
                }
                rec.update(st_aud)
                for k, v in mc_l2.items():
                    rec[f"L2_{k}"] = v
                for k, v in mc_l3.items():
                    rec[f"L3_{k}"] = v

                detail_rows.append(rec)
                row_by_m[mkey] = rec

                traj_rows.append({
                    "Case": case_id, "Method": mkey,
                    "Entry_R": round(float(pe[0]), 3), "Entry_A": round(float(pe[1]), 3), "Entry_S": round(float(pe[2]), 3),
                    "Target_R": round(float(pt[0]), 3), "Target_A": round(float(pt[1]), 3), "Target_S": round(float(pt[2]), 3),
                    "Total_mm": rec["Total_mm"], "Lung_mm": rec["Lung_mm"],
                    "L2_Safe_pct": rec["L2_MC_Safe_pct"], "L3_Safe_pct": rec["L3_MC_Safe_pct"],
                })

            b4 = row_by_m["B4_StaticDual_v32"]
            b5 = row_by_m["B5_EM_UAP_v42"]
            print(
                f"[{idx:02d}/{len(ct_files)}] {case_id} ({time.time()-t0:.1f}s) | "
                f"σ={res['hu_diag']['sigma_noise_raw_hu']:4.1f} sm={res['hu_diag']['smooth_sigma_mm']:.2f} "
                f"μ={res['hu_diag']['mu_muscle_hu']:4.1f} τ={res['hu_diag']['tau_adapt_hu']:.0f} | "
                f"L2 B4:{b4['L2_MC_Safe_pct']:5.1f}%->B5:{b5['L2_MC_Safe_pct']:5.1f}% | "
                f"L3 B4:{b4['L3_MC_Safe_pct']:5.1f}%->B5:{b5['L3_MC_Safe_pct']:5.1f}% | "
                f"PF:{b5['ParetoSize']} ({b5['B5_Tier']})",
                flush=True
            )
            del ct_kji, res
            gc.collect()
        except Exception as e:
            failed.append((case_id, str(e)))
            print(f"[{idx:02d}/{len(ct_files)}] [FAIL] {case_id}: {e}", flush=True)

    save_csv(os.path.join(args.out_dir, f"detail_v42_{args.cohort_tag}.csv"), detail_rows)
    save_csv(os.path.join(args.out_dir, f"trajectories_v42_{args.cohort_tag}.csv"), traj_rows)
    save_csv(os.path.join(args.out_dir, f"adaptive_hu_diag_v42_{args.cohort_tag}.csv"), hu_diag_rows)
    generate_benchmark_report(detail_rows, args.out_dir, cohort_tag=args.cohort_tag)
    print(f"\n=== LungNav v4.2 Benchmark Finished in {(time.time()-t_all)/60.0:.1f} min | Failed: {len(failed)} ===", flush=True)


if __name__ == "__main__":
    main()
