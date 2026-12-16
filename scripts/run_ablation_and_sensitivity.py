"""
Route-A Full Cohort Runner: Component-Wise Ablation Study (B4 -> A1/A2/A3 -> B5),
Uniform Conservative Margin Rebuttal (B4U_UniformMargin vs. B5), and TOPSIS
Weight Sensitivity Analysis (W0..W4) on MSD Task06_Lung (N = 63).

Outputs (publication-ready):
  1) ablation_detail_MSD_63.csv & ablation_summary_MSD_63.csv
  2) sensitivity_detail_MSD_63.csv & sensitivity_summary_MSD_63.csv
  3) Table5_Ablation_Sensitivity_LaTeX.tex (booktabs source for CMPB / MedPhys)
  4) Fig6_Ablation_Margin_Sensitivity_v42.{png,pdf} (300-DPI 3-panel figure)
"""
import os
import sys
import gc
import glob
import time
import argparse
import numpy as np
try:
    import nibabel as nib
except ImportError:
    nib = None
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EMUncertaintyConfig, AdaptiveHUConfig, ParetoConfig
from core.ablation_engine import (
    ABLATION_ORDER,
    WEIGHT_PROFILES,
    plan_ablation_and_sensitivity,
)
from evaluation.monte_carlo_auditor import run_mc_6dof, audit_trajectory_static
from evaluation.stats_and_plots import save_csv


def load_mask_kji(path: str, fallback_shape):
    if not os.path.exists(path):
        return np.zeros(fallback_shape, dtype=np.uint8)
    arr = nib.load(path).get_fdata()
    return (np.transpose(arr, (2, 1, 0)) > 0.5).astype(np.uint8)


def _safe_wilcoxon(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if np.all(np.abs(a - b) < 1e-12):
        return 1.0
    try:
        return float(wilcoxon(a, b)[1])
    except Exception:
        return 1.0


def _fmt_p(p):
    if np.isnan(p):
        return "-"
    if p < 1e-4:
        return f"{p:.2e}"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


def _fmt_p_tex(p):
    if np.isnan(p):
        return "--"
    if p < 1e-4:
        b, e = f"{p:.2e}".split("e")
        return f"${b}\\times 10^{{{int(e)}}}$"
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def generate_ablation_outputs(abl_rows, sens_rows, out_dir: str, cohort_tag: str = "MSD_63"):
    os.makedirs(out_dir, exist_ok=True)
    save_csv(os.path.join(out_dir, f"ablation_detail_{cohort_tag}.csv"), abl_rows)
    save_csv(os.path.join(out_dir, f"sensitivity_detail_{cohort_tag}.csv"), sens_rows)

    # ---------- 1. Ablation & Uniform-Margin Summary Table ----------
    by_m = {m: [r for r in abl_rows if r["Method"] == m] for m in ABLATION_ORDER}
    b5_rs = by_m["B5_EM_UAP_v42"]
    n_cases = len(b5_rs)
    if n_cases == 0:
        return

    abl_summary = []
    tex_abl_rows = []
    label_map = {
        "B4_StaticDual_v32":  "B4: Static-Dual Baseline (v3.2)",
        "A1_AdaptHU_Only":    "A1: +Adaptive HU (M1 Only)",
        "A2_DepthEM_Only":    "A2: +Depth-Adaptive EM (M2 Only)",
        "A3_NoPareto_Scalar": "A3: +M1+M2 (Linear Scalar, No Pareto)",
        "B4U_UniformMargin":  "B4-U: Uniform Margin (6.5/4.0 mm) + M1+M3",
        "B5_EM_UAP_v42":      "B5: Full EM-UAP v4.2 (M1+M2+M3)",
    }

    print("\n" + "=" * 134)
    print(f"Route-A Component-Wise Ablation & Uniform-Margin Rebuttal [{cohort_tag}] (N = {n_cases})")
    print("-" * 134)
    print(f"{'Variant':<20} | {'Tier1%':>6} | {'DualPass%':>9} | {'L2_Safe% (Min)':>16} | {'L3_Safe% (Min)':>16} | {'Lung(mm)':>9} | {'Pleura(°)':>9} | {'p(L3/Lung vs B5)':>18}")
    print("-" * 134)

    for m in ABLATION_ORDER:
        rs = by_m[m]
        t1 = np.mean([r["Tier1_Strict"] for r in rs]) * 100.0
        dp = np.mean([r["DualSafePass"] for r in rs]) * 100.0
        l2 = np.array([r["L2_MC_Safe_pct"] for r in rs], dtype=float)
        l3 = np.array([r["L3_MC_Safe_pct"] for r in rs], dtype=float)
        lg = np.array([r["Lung_mm"] for r in rs], dtype=float)
        tt = np.array([r["Total_mm"] for r in rs], dtype=float)
        pl = np.array([r["Pleura_deg"] for r in rs], dtype=float)
        op = np.array([r["OutPlane_deg"] for r in rs], dtype=float)

        if m != "B5_EM_UAP_v42":
            p_l2 = _safe_wilcoxon([r["L2_MC_Safe_pct"] for r in b5_rs], l2)
            p_l3 = _safe_wilcoxon([r["L3_MC_Safe_pct"] for r in b5_rs], l3)
            p_lg = _safe_wilcoxon([r["Lung_mm"] for r in b5_rs], lg)
            p_pl = _safe_wilcoxon([r["Pleura_deg"] for r in b5_rs], pl)
        else:
            p_l2 = p_l3 = p_lg = p_pl = float("nan")

        ddof = 1 if n_cases > 1 else 0
        abl_summary.append({
            "Method": m,
            "Description": label_map[m],
            "N": n_cases,
            "Tier1_Strict_pct": round(t1, 2),
            "DualSafePass_pct": round(dp, 2),
            "L2_Safe_mean_sd": f"{l2.mean():.2f} ± {l2.std(ddof=ddof):.2f}",
            "L2_Safe_min": round(float(l2.min()), 2),
            "L2_p_vs_B5": _fmt_p(p_l2),
            "L3_Safe_mean_sd": f"{l3.mean():.2f} ± {l3.std(ddof=ddof):.2f}",
            "L3_Safe_min": round(float(l3.min()), 2),
            "L3_ge90_pct": round(float((l3 >= 90.0).mean() * 100.0), 2),
            "L3_p_vs_B5": _fmt_p(p_l3),
            "Lung_mean_sd": f"{lg.mean():.2f} ± {lg.std(ddof=ddof):.2f}",
            "Lung_p_vs_B5": _fmt_p(p_lg),
            "Total_mean_sd": f"{tt.mean():.2f} ± {tt.std(ddof=ddof):.2f}",
            "Pleura_mean_sd": f"{pl.mean():.2f} ± {pl.std(ddof=ddof):.2f}",
            "Pleura_p_vs_B5": _fmt_p(p_pl),
            "OutPlane_mean_sd": f"{op.mean():.2f} ± {op.std(ddof=ddof):.2f}",
        })
        print(
            f"{m:<20} | {t1:5.1f}% | {dp:8.2f}% | {l2.mean():6.2f}% ({l2.min():5.1f}%) | "
            f"{l3.mean():6.2f}% ({l3.min():5.1f}%) | {lg.mean():9.2f} | {pl.mean():9.2f} | "
            f"{_fmt_p(p_l3):>8} / {_fmt_p(p_lg):<8}"
        )
        is_b5 = (m == "B5_EM_UAP_v42")
        lbl_tex = ("\\textbf{" + label_map[m] + "}") if is_b5 else label_map[m]
        p_tex = "--" if is_b5 else (_fmt_p_tex(p_l3) + " / " + _fmt_p_tex(p_lg))
        tex_abl_rows.append(
            f"{lbl_tex} & {t1:.1f} & {dp:.1f} & "
            f"${l2.mean():.2f}\\pm{l2.std(ddof=ddof):.2f}$ [{l2.min():.1f}] & "
            f"${l3.mean():.2f}\\pm{l3.std(ddof=ddof):.2f}$ [{l3.min():.1f}] & "
            f"${lg.mean():.2f}\\pm{lg.std(ddof=ddof):.2f}$ & "
            f"${pl.mean():.2f}\\pm{pl.std(ddof=ddof):.2f}$ & "
            f"{p_tex} \\\\"
        )
    print("=" * 134)
    save_csv(os.path.join(out_dir, f"ablation_summary_{cohort_tag}.csv"), abl_summary)

    # ---------- 2. TOPSIS Weight Sensitivity Summary Table ----------
    w_order = list(WEIGHT_PROFILES.keys())
    by_w = {w: [r for r in sens_rows if r["WeightProfile"] == w] for w in w_order}
    w0_rs = by_w["W0_Balanced"]
    sens_summary = []
    tex_sens_rows = []

    print(f"\nTOPSIS Preference Weight Sensitivity Analysis [{cohort_tag}] (N = {n_cases})")
    print("-" * 116)
    print(f"{'Profile':<16} | {'Weights (f1,f2,f3)':<20} | {'L2_Safe%':>9} | {'L3_Safe%':>9} | {'Lung(mm)':>9} | {'Total(mm)':>9} | {'Pleura(°)':>9} | {'OutPlane(°)':>11}")
    print("-" * 116)
    for wname in w_order:
        rs = by_w[wname]
        wv = WEIGHT_PROFILES[wname]
        w_str = f"({wv[0]:.2f}, {wv[1]:.2f}, {wv[2]:.2f})"
        l2 = np.array([r["L2_MC_Safe_pct"] for r in rs], dtype=float)
        l3 = np.array([r["L3_MC_Safe_pct"] for r in rs], dtype=float)
        lg = np.array([r["Lung_mm"] for r in rs], dtype=float)
        tt = np.array([r["Total_mm"] for r in rs], dtype=float)
        pl = np.array([r["Pleura_deg"] for r in rs], dtype=float)
        op = np.array([r["OutPlane_deg"] for r in rs], dtype=float)
        ddof = 1 if n_cases > 1 else 0

        sens_summary.append({
            "WeightProfile": wname,
            "Weights": w_str,
            "N": n_cases,
            "L2_Safe_mean_sd": f"{l2.mean():.2f} ± {l2.std(ddof=ddof):.2f}",
            "L2_Safe_min": round(float(l2.min()), 2),
            "L3_Safe_mean_sd": f"{l3.mean():.2f} ± {l3.std(ddof=ddof):.2f}",
            "L3_Safe_min": round(float(l3.min()), 2),
            "Lung_mean_sd": f"{lg.mean():.2f} ± {lg.std(ddof=ddof):.2f}",
            "Total_mean_sd": f"{tt.mean():.2f} ± {tt.std(ddof=ddof):.2f}",
            "Pleura_mean_sd": f"{pl.mean():.2f} ± {pl.std(ddof=ddof):.2f}",
            "OutPlane_mean_sd": f"{op.mean():.2f} ± {op.std(ddof=ddof):.2f}",
        })
        print(
            f"{wname:<16} | {w_str:<20} | {l2.mean():8.2f}% | {l3.mean():8.2f}% | "
            f"{lg.mean():9.2f} | {tt.mean():9.2f} | {pl.mean():9.2f} | {op.mean():11.2f}"
        )
        wname_tex = wname.replace("_", "\\_")
        tex_sens_rows.append(
            f"{wname_tex} & {w_str} & "
            f"${l2.mean():.2f}\\pm{l2.std(ddof=ddof):.2f}$ & "
            f"${l3.mean():.2f}\\pm{l3.std(ddof=ddof):.2f}$ & "
            f"${lg.mean():.2f}\\pm{lg.std(ddof=ddof):.2f}$ & "
            f"${tt.mean():.2f}\\pm{tt.std(ddof=ddof):.2f}$ & "
            f"${pl.mean():.2f}\\pm{pl.std(ddof=ddof):.2f}$ & "
            f"${op.mean():.2f}\\pm{op.std(ddof=ddof):.2f}$ \\\\"
        )
    print("-" * 116)
    save_csv(os.path.join(out_dir, f"sensitivity_summary_{cohort_tag}.csv"), sens_summary)

    # ---------- 3. Export Booktabs LaTeX Tables ----------
    cohort_tex = cohort_tag.replace("_", "\\_")
    tex_str = "\n".join([
        "% Route-A Supplemental Tables (Ablation + Uniform Margin Rebuttal + TOPSIS Weight Sensitivity)",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{Component-wise ablation study and comparison against uniform conservative margins on {cohort_tex} ($N={n_cases}$).}}",
        "\\label{tab:ablation_uniform}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Method / Ablation Variant} & \\textbf{Tier-1 (\\%)} & \\textbf{DualPass (\\%)} & \\textbf{L2 Safe (\\%) [Min]} & \\textbf{L3 Safe (\\%) [Min]} & \\textbf{Lung Path (mm)} & \\textbf{Pleura ($^\\circ$)} & \\textbf{$p$ vs.\\ B5 (L3 / Lung)} \\\\",
        "\\midrule",
        *tex_abl_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
        "\\begin{table*}[htbp]",
        "\\centering",
        "\\scriptsize",
        f"\\caption{{TOPSIS preference weight sensitivity analysis across five clinician profiles on the exact Pareto front ({cohort_tex}, $N={n_cases}$).}}",
        "\\label{tab:topsis_sensitivity}",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Preference Profile} & \\textbf{Weights ($w_1,w_2,w_3$)} & \\textbf{L2 Safe (\\%)} & \\textbf{L3 Safe (\\%)} & \\textbf{Lung (mm)} & \\textbf{Total (mm)} & \\textbf{Pleura ($^\\circ$)} & \\textbf{Out-of-Plane ($^\\circ$)} \\\\",
        "\\midrule",
        *tex_sens_rows,
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table*}",
        "",
    ])
    with open(os.path.join(out_dir, f"Table5_Ablation_Sensitivity_{cohort_tag}.tex"), "w", encoding="utf-8") as f:
        f.write(tex_str)

    # ---------- 4. Publication 300-DPI 3-Panel Figure ----------
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.9,
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9), dpi=300)

    # Panel (a): Component-wise Ablation (B4 -> A1 -> A2 -> A3 -> B5)
    ax = axes[0]
    abl_seq = ["B4_StaticDual_v32", "A1_AdaptHU_Only", "A2_DepthEM_Only", "A3_NoPareto_Scalar", "B5_EM_UAP_v42"]
    abl_lbl = ["B4\n(Base)", "A1\n(+M1)", "A2\n(+M2)", "A3\n(+M1+M2)", "B5\n(Full)"]
    x = np.arange(len(abl_seq))
    w = 0.34
    v_l2 = [np.mean([r["L2_MC_Safe_pct"] for r in by_m[m]]) for m in abl_seq]
    v_l3 = [np.mean([r["L3_MC_Safe_pct"] for r in by_m[m]]) for m in abl_seq]
    v_lg = [np.mean([r["Lung_mm"] for r in by_m[m]]) for m in abl_seq]

    ax.bar(x - w/2, v_l2, w, label="L2 Standard EM Safe (%)", color="#3288BD", edgecolor="#1D4E6E", lw=0.6)
    ax.bar(x + w/2, v_l3, w, label="L3 Degraded EM Safe (%)", color="#2A9D6F", edgecolor="#165C40", lw=0.6)
    for xi, val in zip(x, v_l3):
        ax.text(xi + w/2, val + 0.35, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#145A32")
    ymin_a = max(0.0, min(min(v_l2), min(v_l3)) - 6.0)
    ax.set_ylim(min(ymin_a, 90.0), 103.5)
    ax.set_xticks(x); ax.set_xticklabels(abl_lbl, fontsize=8.2)
    ax.set_ylabel("EM Safety Rate (%)", fontsize=9.5, fontweight="bold")
    ax2 = ax.twinx()
    ln = ax2.plot(x, v_lg, color="#D95F59", marker="D", lw=1.9, markersize=5.5, linestyle="--", label="Lung Path (mm)")
    ax2.set_ylabel("Lung Path Length (mm)", fontsize=9.2, fontweight="bold", color="#A93226")
    ax2.set_ylim(min(v_lg) * 0.72, max(v_lg) * 1.18)
    ax.set_title("(a) Component-Wise Ablation (M1, M2, M3)", fontsize=10.2, fontweight="bold", pad=8)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2_lbl = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2_lbl, fontsize=7.2, loc="lower left", frameon=True, framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False); ax2.spines["top"].set_visible(False)

    # Panel (b): Depth-Adaptive (B5) vs. Uniform Conservative Margin (B4U) vs. Static (B4)
    ax = axes[1]
    cmp_m = ["B4_StaticDual_v32", "B4U_UniformMargin", "B5_EM_UAP_v42"]
    cmp_l = ["B4 Static\n(5/2 mm)", "B4-U Uniform\n(6.5/4.0 mm)", "B5 Depth-Adaptive\n(EM-UAP v4.2)"]
    xc = np.arange(len(cmp_m))
    wc = 0.25
    t1_c = [np.mean([r["Tier1_Strict"] for r in by_m[m]]) * 100.0 for m in cmp_m]
    l3_c = [np.mean([r["L3_MC_Safe_pct"] for r in by_m[m]]) for m in cmp_m]
    lg_c = [np.mean([r["Lung_mm"] for r in by_m[m]]) for m in cmp_m]

    ax.bar(xc - wc, t1_c, wc, label="Tier-1 Strict Feasibility (%)", color="#8C6BB1", edgecolor="#4A2E70", lw=0.6)
    ax.bar(xc,      l3_c, wc, label="L3 Degraded EM Safe (%)", color="#2A9D6F", edgecolor="#165C40", lw=0.6)
    for xi, v1, v3 in zip(xc, t1_c, l3_c):
        ax.text(xi - wc, v1 + 1.2, f"{v1:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#4A2E70")
        ax.text(xi,      v3 + 1.2, f"{v3:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#145A32")
    ax.set_ylim(0, 118)
    ax.set_xticks(xc); ax.set_xticklabels(cmp_l, fontsize=8.2)
    ax.set_ylabel("Feasibility & L3 Safety (%)", fontsize=9.5, fontweight="bold")
    axb2 = ax.twinx()
    axb2.bar(xc + wc, lg_c, wc, label="Lung Path (mm)", color="#E69F00", edgecolor="#9C6B00", lw=0.6, alpha=0.88)
    for xi, vl in zip(xc, lg_c):
        axb2.text(xi + wc, vl + 0.5, f"{vl:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#8C5D00")
    axb2.set_ylim(0, max(lg_c) * 1.48)
    axb2.set_ylabel("Intrapulmonary Path (mm)", fontsize=9.2, fontweight="bold", color="#8C5D00")
    ax.set_title("(b) Depth-Adaptive vs. Uniform Margin", fontsize=10.2, fontweight="bold", pad=8)
    hb1, lb1 = ax.get_legend_handles_labels()
    hb2, lb2 = axb2.get_legend_handles_labels()
    ax.legend(hb1 + hb2, lb1 + lb2, fontsize=7.2, loc="upper left", frameon=True, framealpha=0.95)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False); axb2.spines["top"].set_visible(False)

    # Panel (c): TOPSIS Preference Weight Sensitivity across 5 Clinical Profiles
    ax = axes[2]
    xw = np.arange(len(w_order))
    w_lbls = ["W0\nBalanced\n(.45,.30,.25)", "W1\nSafety\n(.70,.15,.15)", "W2\nTrauma\n(.25,.55,.20)", "W3\nAccess\n(.25,.20,.55)", "W4\nEqual\n(.33,.33,.33)"]
    wl2 = [np.mean([r["L2_MC_Safe_pct"] for r in by_w[wk]]) for wk in w_order]
    wl3 = [np.mean([r["L3_MC_Safe_pct"] for r in by_w[wk]]) for wk in w_order]
    wlg = [np.mean([r["Lung_mm"] for r in by_w[wk]]) for wk in w_order]

    ax.plot(xw, wl2, marker="o", lw=2.1, markersize=6.5, color="#3288BD", label="L2 EM Safe (%)")
    ax.plot(xw, wl3, marker="s", lw=2.1, markersize=6.0, color="#2A9D6F", label="L3 EM Safe (%)")
    for xi, v2, v3 in zip(xw, wl2, wl3):
        ax.text(xi, v2 + 0.35, f"{v2:.1f}", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#1D4E6E")
        ax.text(xi, v3 - 0.55, f"{v3:.1f}", ha="center", va="top", fontsize=7.3, fontweight="bold", color="#145A32")
    ymin_c = max(80.0, min(min(wl2), min(wl3)) - 3.5)
    ax.set_ylim(ymin_c, 102.0)
    ax.set_xticks(xw); ax.set_xticklabels(w_lbls, fontsize=7.6)
    ax.set_ylabel("EM Safety Rate (%)", fontsize=9.5, fontweight="bold")
    axc2 = ax.twinx()
    axc2.bar(xw, wlg, 0.42, alpha=0.28, color="#E69F00", edgecolor="#B87A14", lw=0.8, label="Lung Path (mm)")
    axc2.set_ylabel("Lung Path Length (mm)", fontsize=9.2, fontweight="bold", color="#8C5D00")
    axc2.set_ylim(0, max(wlg) * 1.45)
    ax.set_title("(c) TOPSIS Weight Sensitivity (5 Profiles)", fontsize=10.2, fontweight="bold", pad=8)
    hc1, lc1 = ax.get_legend_handles_labels()
    hc2, lc2 = axc2.get_legend_handles_labels()
    ax.legend(hc1 + hc2, lc1 + lc2, fontsize=7.2, loc="lower left", frameon=True, framealpha=0.95)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False); axc2.spines["top"].set_visible(False)

    plt.tight_layout(pad=1.2)
    for ext in ["png", "pdf"]:
        fp = os.path.join(out_dir, f"Fig6_Ablation_Margin_Sensitivity_{cohort_tag}.{ext}")
        plt.savefig(fp, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {os.path.join(out_dir, f'Fig6_Ablation_Margin_Sensitivity_{cohort_tag}.png')} & .pdf", flush=True)


def main():
    parser = argparse.ArgumentParser(description="LungNav v4.2 Route-A Ablation & Sensitivity Benchmark")
    parser.add_argument("--images_dir", default="/mnt/Task06_Lung/imagesTr")
    parser.add_argument("--labels_dir", default="/mnt/Task06_Lung/labelsTr")
    parser.add_argument("--seg_root", default="/mnt/lung_nav/output")
    parser.add_argument("--out_dir", default="/mnt/lung_nav/v42_ablation_results")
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
    print(f"=== LungNav v4.2 Route-A Ablation & Sensitivity [{args.cohort_tag}] | Found {len(ct_files)} CT scans ===", flush=True)

    abl_rows = []
    sens_rows = []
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

            res = plan_ablation_and_sensitivity(
                ct_kji, tumor_kji, bones_kji, med_kji, abd_kji, vessels_kji, lung_kji, body_kji,
                M_ijk2ras, spacing_xyz, em_cfg=em_cfg, hu_cfg=hu_cfg, pareto_cfg=pareto_cfg,
            )

            obs_org = (bones_kji > 0) | (med_kji > 0) | (abd_kji > 0) | (vessels_kji > 0)
            obs_vit = (med_kji > 0) | (abd_kji > 0)
            obs_gt_hu = res["obs_hu_gt_audit"]
            obs_dual = (obs_org | (obs_gt_hu > 0)).astype(np.uint8)

            # Audit all 6 ablation/margin variants (cache MC by trajectory index for speed!)
            audit_cache = {}

            def _audit_entry(mrec):
                key = int(mrec["idx"])
                if key in audit_cache:
                    return audit_cache[key]
                pe, pt = mrec["entry_ras"], mrec["target_ras"]
                st = audit_trajectory_static(pe, pt, ct_kji, obs_org.astype(np.uint8), obs_gt_hu, tumor_kji, M_ras2ijk)
                mc2 = run_mc_6dof(pe, pt, obs_dual, obs_vit.astype(np.uint8), tumor_kji, M_ras2ijk, 1.2, 1.0, 0.0, args.n_mc, rng)
                mc3 = run_mc_6dof(pe, pt, obs_dual, obs_vit.astype(np.uint8), tumor_kji, M_ras2ijk, 1.8, 1.5, 0.0, args.n_mc, rng)
                out = (st, mc2, mc3)
                audit_cache[key] = out
                return out

            row_m = {}
            for mkey in ABLATION_ORDER:
                mrec = res["ablation"][mkey]
                st, mc2, mc3 = _audit_entry(mrec)
                rec = {
                    "Case": case_id,
                    "Method": mkey,
                    "SigmaNoiseRaw_HU": res["hu_diag"]["sigma_noise_raw_hu"],
                    "TauAdapt_HU": res["hu_diag"]["tau_adapt_hu"],
                    "Tier": mrec["Tier"],
                    "Tier1_Strict": mrec["Tier1_Strict"],
                    "ParetoSize": mrec["ParetoSize"],
                    "Total_mm": round(mrec["Total_mm"], 2),
                    "Lung_mm": round(mrec["Lung_mm"], 2),
                    "OutPlane_deg": round(mrec["OutPlane_deg"], 2),
                    "Pleura_deg": round(mrec["Pleura_deg"], 2),
                    "EM_Z_Std": round(mrec["EM_Z_Std"], 2),
                    "EM_PredColl_pct": round(mrec["EM_PredColl_pct"], 2),
                }
                rec.update(st)
                for k, v in mc2.items():
                    rec[f"L2_{k}"] = v
                for k, v in mc3.items():
                    rec[f"L3_{k}"] = v
                abl_rows.append(rec)
                row_m[mkey] = rec

            for wname in WEIGHT_PROFILES:
                wrec = res["sensitivity"][wname]
                st, mc2, mc3 = _audit_entry(wrec)
                srec = {
                    "Case": case_id,
                    "WeightProfile": wname,
                    "Tier": wrec["Tier"],
                    "ParetoSize": wrec["ParetoSize"],
                    "Total_mm": round(wrec["Total_mm"], 2),
                    "Lung_mm": round(wrec["Lung_mm"], 2),
                    "OutPlane_deg": round(wrec["OutPlane_deg"], 2),
                    "Pleura_deg": round(wrec["Pleura_deg"], 2),
                    "DualSafePass": st["DualSafePass"],
                    "L2_MC_Safe_pct": mc2["MC_Safe_pct"],
                    "L3_MC_Safe_pct": mc3["MC_Safe_pct"],
                }
                sens_rows.append(srec)

            print(
                f"[{idx:02d}/{len(ct_files)}] {case_id} ({time.time()-t0:.1f}s) | "
                f"L3: B4={row_m['B4_StaticDual_v32']['L3_MC_Safe_pct']:5.1f}% "
                f"A1={row_m['A1_AdaptHU_Only']['L3_MC_Safe_pct']:5.1f}% "
                f"A2={row_m['A2_DepthEM_Only']['L3_MC_Safe_pct']:5.1f}% "
                f"A3={row_m['A3_NoPareto_Scalar']['L3_MC_Safe_pct']:5.1f}% "
                f"B4U={row_m['B4U_UniformMargin']['L3_MC_Safe_pct']:5.1f}%({row_m['B4U_UniformMargin']['Tier'][:5]}) "
                f"B5={row_m['B5_EM_UAP_v42']['L3_MC_Safe_pct']:5.1f}%({row_m['B5_EM_UAP_v42']['Tier'][:5]})",
                flush=True
            )
            del ct_kji, res
            gc.collect()
        except Exception as e:
            failed.append((case_id, str(e)))
            print(f"[{idx:02d}/{len(ct_files)}] [FAIL] {case_id}: {e}", flush=True)

    generate_ablation_outputs(abl_rows, sens_rows, args.out_dir, cohort_tag=args.cohort_tag)
    print(f"\n=== Route-A Ablation & Sensitivity Finished in {(time.time()-t_all)/60.0:.1f} min | Failed: {len(failed)} ===", flush=True)


if __name__ == "__main__":
    main()
