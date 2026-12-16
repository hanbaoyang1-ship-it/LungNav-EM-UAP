"""
Cross-Protocol & Low-Dose CT Stress Test (LungNav v4.2 Innovation 1 Validation).
Proves that Physics-Decoupled Noise-Adaptive Pre-Filtering + Unbiased Muscle-Anchored
HU (B5 v4.2) maintains rock-solid safety & lung path stability under simulated low-dose
quantum noise (sigma=35-55 HU) and scanner HU calibration drift (+25 / +30 HU),
audited objectively against the clean-CT physical GT mask (fixed 180 HU, >=8 mm^3).
"""
import os
import sys
import gc
import glob
import argparse
import numpy as np
import nibabel as nib
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMUncertaintyConfig, AdaptiveHUConfig, ParetoConfig
from core.planner_engine import plan_all_five_methods
from evaluation.monte_carlo_auditor import run_mc_6dof
from evaluation.stats_and_plots import save_csv


STRESS_CONDITIONS = [
    ("C0_Original",       0.0,   0.0),
    ("C1_LowDose_35HU",  35.0,   0.0),
    ("C2_UltraLow_55HU", 55.0,   0.0),
    ("C3_Shift_Plus30",   0.0,  30.0),
    ("C4_LowDose_Shift", 40.0,  25.0),
]


def load_mask_kji(path, shape):
    if not os.path.exists(path):
        return np.zeros(shape, dtype=np.uint8)
    return (np.transpose(nib.load(path).get_fdata(), (2, 1, 0)) > 0.5).astype(np.uint8)


def _fmt_p(a, b):
    if np.all(np.abs(np.asarray(a) - np.asarray(b)) < 1e-12):
        return "ns"
    try:
        _, p = wilcoxon(a, b)
        if p < 0.001:
            return "p<0.001***"
        if p < 0.01:
            return f"p={p:.3f}**"
        if p < 0.05:
            return f"p={p:.3f}*"
        return f"p={p:.2f}"
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser(description="LungNav v4.2 Cross-Protocol Stress Test")
    parser.add_argument("--images_dir", default="/mnt/Task06_Lung/imagesTr")
    parser.add_argument("--labels_dir", default="/mnt/Task06_Lung/labelsTr")
    parser.add_argument("--seg_root", default="/mnt/lung_nav/output")
    parser.add_argument("--out_dir", default="/mnt/lung_nav/v42_journal_results/stress_test")
    parser.add_argument("--max_cases", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(2026)

    ct_files = sorted([
        f for f in glob.glob(os.path.join(args.images_dir, "*.nii.gz"))
        if not os.path.basename(f).startswith("._")
    ])
    step = max(1, len(ct_files) // args.max_cases)
    selected = ct_files[::step][:args.max_cases]
    print(f"=== LungNav v4.2 Cross-Protocol Stress Test on {len(selected)} Cases x {len(STRESS_CONDITIONS)} Conditions ===", flush=True)

    rows = []
    for idx, ct_path in enumerate(selected, 1):
        case_id = os.path.basename(ct_path).replace(".nii.gz", "")
        lbl_path = os.path.join(args.labels_dir, f"{case_id}.nii.gz")
        mdir = os.path.join(args.seg_root, case_id, "merged_for_planning")
        if not os.path.exists(mdir):
            mdir = os.path.join(args.seg_root, case_id)
        if not os.path.exists(os.path.join(mdir, "obs_bones.nii.gz")):
            continue

        ct_nii = nib.load(ct_path)
        M_ijk2ras = ct_nii.affine.astype(np.float64)
        M_ras2ijk = np.linalg.inv(M_ijk2ras)
        spacing_xyz = tuple(float(s) for s in ct_nii.header.get_zooms()[:3])
        ct_clean = np.transpose(ct_nii.get_fdata(dtype=np.float32), (2, 1, 0))

        tumor_kji = load_mask_kji(lbl_path, ct_clean.shape)
        bones_kji = load_mask_kji(os.path.join(mdir, "obs_bones.nii.gz"), ct_clean.shape)
        med_kji = load_mask_kji(os.path.join(mdir, "obs_mediastinum.nii.gz"), ct_clean.shape)
        abd_kji = load_mask_kji(os.path.join(mdir, "obs_abdomen.nii.gz"), ct_clean.shape)
        vessels_kji = load_mask_kji(os.path.join(mdir, "obs_lung_vessels.nii.gz"), ct_clean.shape)
        lung_kji = load_mask_kji(os.path.join(mdir, "lung_parenchyma.nii.gz"), ct_clean.shape)
        body_kji = load_mask_kji(os.path.join(mdir, "body_trunc.nii.gz"), ct_clean.shape)

        # Objective clean-CT physical GT obstacle union (fixed 180 HU, >=8 mm^3, percolation-free)
        obs_org = (bones_kji > 0) | (med_kji > 0) | (abd_kji > 0) | (vessels_kji > 0)
        obs_vit = (med_kji > 0) | (abd_kji > 0)
        res_clean = plan_all_five_methods(
            ct_clean, tumor_kji, bones_kji, med_kji, abd_kji, vessels_kji, lung_kji, body_kji,
            M_ijk2ras, spacing_xyz, max_cand_3d=4000, n_steps=200
        )
        obs_gt_dual = (obs_org | (res_clean["obs_hu_gt_audit"] > 0)).astype(np.uint8)

        for cname, noise_sd, hu_shift in STRESS_CONDITIONS:
            if noise_sd == 0.0 and hu_shift == 0.0:
                res = res_clean
            else:
                ct_pert = ct_clean + hu_shift
                if noise_sd > 0:
                    ct_pert = ct_pert + rng.normal(0.0, noise_sd, size=ct_clean.shape).astype(np.float32)
                res = plan_all_five_methods(
                    ct_pert, tumor_kji, bones_kji, med_kji, abd_kji, vessels_kji, lung_kji, body_kji,
                    M_ijk2ras, spacing_xyz, max_cand_3d=4000, n_steps=200
                )
                del ct_pert

            for mkey in ["B4_StaticDual_v32", "B5_EM_UAP_v42"]:
                mrec = res["methods"][mkey]
                mc = run_mc_6dof(
                    mrec["entry_ras"], mrec["target_ras"], obs_gt_dual, obs_vit.astype(np.uint8),
                    tumor_kji, M_ras2ijk, sigma_p_mm=1.2, sigma_deg=1.0, n_mc=300, rng=rng
                )
                rows.append({
                    "Case": case_id, "Condition": cname, "Method": mkey,
                    "SigmaNoiseRaw_HU": res["hu_diag"]["sigma_noise_raw_hu"],
                    "SmoothSigma_mm": res["hu_diag"]["smooth_sigma_mm"],
                    "MuMuscle_HU": res["hu_diag"]["mu_muscle_hu"],
                    "TauAdapt_HU": res["hu_diag"]["tau_adapt_hu"],
                    "Total_mm": round(mrec["Total_mm"], 2),
                    "Lung_mm": round(mrec["Lung_mm"], 2),
                    "L2_MC_Safe_pct": mc["MC_Safe_pct"],
                    "L2_MC_Overall_pct": mc["MC_Overall_pct"],
                })
        print(f"[{idx:02d}/{len(selected)}] {case_id} stress conditions finished.", flush=True)
        del ct_clean
        gc.collect()

    save_csv(os.path.join(args.out_dir, "stress_test_detail_v42.csv"), rows)

    summary = []
    cond_names = [c[0] for c in STRESS_CONDITIONS]
    for cn in cond_names:
        for mk in ["B4_StaticDual_v32", "B5_EM_UAP_v42"]:
            sub = [r for r in rows if r["Condition"] == cn and r["Method"] == mk]
            if not sub:
                continue
            l2s = [r["L2_MC_Safe_pct"] for r in sub]
            summary.append({
                "Condition": cn, "Method": mk,
                "SigmaNoise_mean_HU": round(float(np.mean([r["SigmaNoiseRaw_HU"] for r in sub])), 1),
                "MuMuscle_mean_HU": round(float(np.mean([r["MuMuscle_HU"] for r in sub])), 1),
                "TauAdapt_mean_HU": round(float(np.mean([r["TauAdapt_HU"] for r in sub])), 1),
                "L2_Safe_mean": round(float(np.mean(l2s)), 2),
                "L2_Safe_min": round(float(np.min(l2s)), 2),
                "Lung_mean_mm": round(float(np.mean([r["Lung_mm"] for r in sub])), 2),
                "Total_mean_mm": round(float(np.mean([r["Total_mm"] for r in sub])), 2),
            })
    save_csv(os.path.join(args.out_dir, "stress_test_summary_v42.csv"), summary)

    # Publication-ready 3-panel 300 DPI stress test figure
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.8), dpi=300)
    x = np.arange(len(cond_names))
    w = 0.34
    xlabels = [c.replace("_", "\n") for c in cond_names]

    v4_safe = [next(r["L2_Safe_mean"] for r in summary if r["Condition"] == c and r["Method"] == "B4_StaticDual_v32") for c in cond_names]
    v5_safe = [next(r["L2_Safe_mean"] for r in summary if r["Condition"] == c and r["Method"] == "B5_EM_UAP_v42") for c in cond_names]
    v4_min  = [next(r["L2_Safe_min"]  for r in summary if r["Condition"] == c and r["Method"] == "B4_StaticDual_v32") for c in cond_names]
    v5_min  = [next(r["L2_Safe_min"]  for r in summary if r["Condition"] == c and r["Method"] == "B5_EM_UAP_v42") for c in cond_names]

    ax = axes[0]
    ax.bar(x - w/2, v4_safe, w, label="B4 Fixed HU>180 (Mean)", color="#F39C12")
    ax.bar(x + w/2, v5_safe, w, label="B5 EM-UAP v4.2 (Mean)", color="#27AE60")
    ax.plot(x - w/2, v4_min, marker="v", linestyle="--", color="#C0392B", lw=1.4, label="B4 Worst-Case Min")
    ax.plot(x + w/2, v5_min, marker="^", linestyle="-",  color="#145A32", lw=1.4, label="B5 Worst-Case Min")
    ymin = max(0.0, min(min(v4_min), min(v5_min)) - 8.0)
    ax.set_ylim(min(ymin, 80.0), 104.0)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylabel("L2 EM Safety Rate (%)")
    ax.set_title("(a) Mean & Worst-Case EM Safety", fontweight="bold")
    ax.legend(fontsize=7.4, loc="lower left"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    v4_lng = [next(r["Lung_mean_mm"] for r in summary if r["Condition"] == c and r["Method"] == "B4_StaticDual_v32") for c in cond_names]
    v5_lng = [next(r["Lung_mean_mm"] for r in summary if r["Condition"] == c and r["Method"] == "B5_EM_UAP_v42") for c in cond_names]
    ax = axes[1]
    ax.bar(x - w/2, v4_lng, w, label="B4 Fixed HU>180 (v3.2)", color="#F39C12")
    ax.bar(x + w/2, v5_lng, w, label="B5 EM-UAP v4.2", color="#27AE60")
    for xi, cn, l4, l5 in zip(x, cond_names, v4_lng, v5_lng):
        a4 = [r["Lung_mm"] for r in rows if r["Condition"] == cn and r["Method"] == "B4_StaticDual_v32"]
        a5 = [r["Lung_mm"] for r in rows if r["Condition"] == cn and r["Method"] == "B5_EM_UAP_v42"]
        pt = _fmt_p(a5, a4)
        ax.text(xi, max(l4, l5) + 1.2, pt, ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_ylim(0, max(max(v4_lng), max(v5_lng)) * 1.25)
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.0)
    ax.set_ylabel("Intrapulmonary Path Length (mm)")
    ax.set_title("(b) Intrapulmonary Trajectory Stability", fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    tau_m = [next(r["TauAdapt_mean_HU"] for r in summary if r["Condition"] == c and r["Method"] == "B5_EM_UAP_v42") for c in cond_names]
    sig_m = [next(r["SigmaNoise_mean_HU"] for r in summary if r["Condition"] == c and r["Method"] == "B5_EM_UAP_v42") for c in cond_names]
    ax = axes[2]
    l1 = ax.plot(x, tau_m, marker="o", lw=2.2, color="#2980B9", label="Calibrated τ_adapt (HU)")
    ax.axhline(180.0, color="#27AE60", linestyle=":", lw=1.3, label="Fixed Ref (180 HU)")
    for xi, tv in zip(x, tau_m):
        ax.text(xi, tv + 2.5, f"{tv:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B4F72")
    ax.set_ylim(155, 240); ax.set_ylabel("Calibrated Threshold τ_adapt (HU)", color="#1B4F72")
    ax.set_xticks(x); ax.set_xticklabels(xlabels, fontsize=8.0)
    ax2 = ax.twinx()
    l2 = ax2.plot(x, sig_m, marker="s", linestyle="--", lw=1.6, color="#E74C3C", label="Measured σ_noise (HU)")
    ax2.set_ylabel("Laplacian Quantum Noise σ (HU)", color="#C0392B")
    ax2.set_ylim(0, max(sig_m) * 1.35)
    ax.set_title("(c) Physics-Decoupled Calibration Trace", fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.6, loc="upper left")
    ax.grid(True, linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.2)
    plt.savefig(os.path.join(args.out_dir, "fig_stress_protocol_shift_v42.png"), dpi=300)
    plt.close(fig)
    print(f"LungNav v4.2 stress test completed -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
