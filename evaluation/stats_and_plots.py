"""
Publication-grade statistical testing (Paired Wilcoxon, Exact McNemar, Spearman
calibration) and 300-DPI journal figures for LungNav v4.2 (CAS Tier 2-3).
"""
import os
import csv
from typing import List, Dict
import numpy as np
from scipy.stats import wilcoxon, spearmanr, binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METHODS_ORDER = [
    "B1_Shortest",
    "B2_AxialOnly",
    "B3_LitSemantic",
    "B4_StaticDual_v32",
    "B5_EM_UAP_v42",
]
METHOD_LABELS = [
    "B1\nShortest",
    "B2\nAxial-Only",
    "B3\nLit-Semantic",
    "B4\nStatic-Dual\n(v3.2)",
    "B5\nEM-UAP\n(v4.2 Proposed)",
]
METHOD_COLORS = ["#E05A47", "#8E44AD", "#2980B9", "#F39C12", "#27AE60"]


def save_csv(path: str, rows: List[Dict]):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _safe_wilcoxon_str(a: np.ndarray, b: np.ndarray) -> str:
    if np.all(np.abs(a - b) < 1e-12):
        return "1.000e+00"
    try:
        _, p = wilcoxon(a, b)
        return f"{p:.3e}"
    except Exception:
        return "N/A"


def generate_benchmark_report(detail_rows: List[Dict], out_dir: str, cohort_tag: str = "MSD_63"):
    os.makedirs(out_dir, exist_ok=True)
    by_m = {m: [r for r in detail_rows if r["Method"] == m] for m in METHODS_ORDER}
    n_cases = len(by_m["B5_EM_UAP_v42"])
    if n_cases == 0:
        return

    b5_rows = by_m["B5_EM_UAP_v42"]
    summary_rows = []

    print("\n" + "=" * 126)
    print(f"LungNav v4.2 Benchmark Summary [{cohort_tag}] (N = {n_cases})")
    print("-" * 126)
    print(f"{'Method':<19} | {'DualPass%':>9} | {'L2_Safe%':>9} | {'L3_Safe%':>9} | {'L2_MinCase%':>11} | {'Lung(mm)':>9} | {'Total(mm)':>9} | {'p(L2 vs B5)':>11}")
    print("-" * 126)

    for m in METHODS_ORDER:
        rs = by_m[m]
        dp = np.mean([r["DualSafePass"] for r in rs]) * 100.0
        l2_s = np.array([r["L2_MC_Safe_pct"] for r in rs], dtype=float)
        l2_ov = np.array([r["L2_MC_Overall_pct"] for r in rs], dtype=float)
        l3_s = np.array([r["L3_MC_Safe_pct"] for r in rs], dtype=float)
        lng = np.array([r["Lung_mm"] for r in rs], dtype=float)
        tot = np.array([r["Total_mm"] for r in rs], dtype=float)
        z_std = np.array([min(r["EM_Z_Std"], 20.0) for r in rs], dtype=float)

        if m != "B5_EM_UAP_v42":
            b5_l2 = np.array([r["L2_MC_Safe_pct"] for r in b5_rows], dtype=float)
            b5_l3 = np.array([r["L3_MC_Safe_pct"] for r in b5_rows], dtype=float)
            b5_dp = np.array([r["DualSafePass"] for r in b5_rows], dtype=int)
            cur_dp = np.array([r["DualSafePass"] for r in rs], dtype=int)
            p_l2_str = _safe_wilcoxon_str(b5_l2, l2_s)
            p_l3_str = _safe_wilcoxon_str(b5_l3, l3_s)
            b_win = int(np.sum((b5_dp == 1) & (cur_dp == 0)))
            c_win = int(np.sum((b5_dp == 0) & (cur_dp == 1)))
            p_mc = binomtest(b_win, b_win + c_win, 0.5).pvalue if (b_win + c_win) > 0 else 1.0
            p_dp_str = f"{p_mc:.3e}"
        else:
            p_l2_str, p_l3_str, p_dp_str = "-", "-", "-"

        summary_rows.append({
            "Cohort": cohort_tag, "Method": m, "N": n_cases,
            "DualSafePass_pct": round(dp, 2),
            "DualPass_p_vs_B5": p_dp_str,
            "L2_Safe_mean_sd": f"{l2_s.mean():.2f} ± {l2_s.std():.2f}",
            "L2_Safe_min": round(float(l2_s.min()), 2),
            "L2_Safe_ge95_pct": round(float((l2_s >= 95.0).mean() * 100.0), 2),
            "L2_Safe_p_vs_B5": p_l2_str,
            "L2_Overall_mean_sd": f"{l2_ov.mean():.2f} ± {l2_ov.std():.2f}",
            "L3_Safe_mean_sd": f"{l3_s.mean():.2f} ± {l3_s.std():.2f}",
            "L3_Safe_min": round(float(l3_s.min()), 2),
            "L3_Safe_ge90_pct": round(float((l3_s >= 90.0).mean() * 100.0), 2),
            "L3_Safe_p_vs_B5": p_l3_str,
            "Lung_mean_sd": f"{lng.mean():.2f} ± {lng.std():.2f}",
            "Total_mean_sd": f"{tot.mean():.2f} ± {tot.std():.2f}",
            "EM_Z_Std_median": round(float(np.median(z_std)), 2),
        })
        print(
            f"{m:<19} | {dp:8.1f}% | {l2_s.mean():8.2f}% | {l3_s.mean():8.2f}% | "
            f"{l2_s.min():10.1f}% | {lng.mean():9.2f} | {tot.mean():9.2f} | {p_l2_str:>11}"
        )
    print("=" * 126)

    save_csv(os.path.join(out_dir, f"summary_v42_{cohort_tag}.csv"), summary_rows)

    # 300-DPI 4-panel journal comparison figure
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 10.0), dpi=300)

    # (a) L2 Standard EM Safety & L3 Degraded EM Safety bar comparison
    ax = axes[0, 0]
    x = np.arange(len(METHODS_ORDER))
    w = 0.26
    v_dp = [np.mean([r["DualSafePass"] for r in by_m[m]]) * 100.0 for m in METHODS_ORDER]
    v_l2 = [np.mean([r["L2_MC_Safe_pct"] for r in by_m[m]]) for m in METHODS_ORDER]
    v_l3 = [np.mean([r["L3_MC_Safe_pct"] for r in by_m[m]]) for m in METHODS_ORDER]
    ax.bar(x - w, v_dp, w, label="Nominal Dual-Safe Pass (%)", color="#2ECC71")
    ax.bar(x,     v_l2, w, label="L2 Standard EM Safe (1.2mm,1.0°)", color="#3498DB")
    ax.bar(x + w, v_l3, w, label="L3 Degraded EM Safe (1.8mm,1.5°)", color="#F39C12")
    for xi, val in zip(x, v_l2):
        ax.text(xi, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#1B4F72")
    ax.axhline(95.0, color="#1E8449", linestyle=":", linewidth=1.2)
    ax.set_xticks(x); ax.set_xticklabels(METHOD_LABELS, fontsize=8.2)
    ax.set_ylim(0, 118); ax.set_ylabel("Safety Rate (%)", fontsize=10)
    ax.set_title(f"(a) Five-Method EM Safety Benchmark ({cohort_tag}, N={n_cases})", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (b) Tail-Risk Robustness under L3 Degraded EM
    ax = axes[0, 1]
    data_l3 = [[r["L3_MC_Safe_pct"] for r in by_m[m]] for m in METHODS_ORDER]
    bp = ax.boxplot(data_l3, patch_artist=True, showmeans=True,
                    medianprops=dict(color="#C0392B", lw=1.8))
    for patch, c in zip(bp["boxes"], METHOD_COLORS):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.axhline(90.0, color="#1E8449", linestyle="--", lw=1.0, label="90% High-Safety Threshold")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(METHOD_LABELS, fontsize=8.2)
    ax.set_ylim(-5, 108); ax.set_ylabel("L3 Degraded EM Safety Rate (%)", fontsize=10)
    ax.set_title("(b) Worst-Case Tail Robustness (L3: 1.8 mm, 1.5°)", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower right"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    # (c) Analytical Rayleigh Risk Bound vs. Empirical 6-DoF Monte Carlo Collision Rate
    ax = axes[1, 0]
    pred_all = np.array([r["EM_PredColl_pct"] for r in detail_rows], dtype=float)
    emp_all = np.array([r["L2_MC_EmpColl_pct"] for r in detail_rows], dtype=float)
    rho, _ = spearmanr(pred_all, emp_all) if len(pred_all) > 3 else (0.0, 1.0)
    for m, col, lbl in zip(METHODS_ORDER, METHOD_COLORS, ["B1", "B2", "B3", "B4 (v3.2)", "B5 (v4.2)"]):
        px = [r["EM_PredColl_pct"] for r in by_m[m]]
        py = [r["L2_MC_EmpColl_pct"] for r in by_m[m]]
        ax.scatter(px, py, s=26, alpha=0.72, color=col, label=lbl, edgecolors="white", linewidths=0.3)
    ax.plot([0, 100], [0, 100], "k--", lw=1.2, alpha=0.6, label="Conservative Upper-Bound Line (y=x)")
    ax.set_xlim(-3, 105); ax.set_ylim(-3, 105)
    ax.set_xlabel("Analytical Rayleigh Collision Risk Bound (%)", fontsize=9.8)
    ax.set_ylabel("Empirical 6-DoF Monte Carlo Collision Rate (%)", fontsize=9.8)
    ax.set_title(f"(c) Analytical-vs-MC Risk Calibration (Spearman ρ={rho:.3f})", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper left"); ax.grid(True, linestyle="--", alpha=0.35)

    # (d) Standardized Depth-Adaptive Safety Margin Z
    ax = axes[1, 1]
    data_z = [[min(r["EM_Z_Std"], 10.0) for r in by_m[m]] for m in METHODS_ORDER]
    bp2 = ax.boxplot(data_z, patch_artist=True, showmeans=True,
                     medianprops=dict(color="#C0392B", lw=1.8))
    for patch, c in zip(bp2["boxes"], METHOD_COLORS):
        patch.set_facecolor(c); patch.set_alpha(0.75)
    ax.axhline(2.15, color="#1E8449", linestyle="--", lw=1.2, label="Tier-1 Target Z-Margin (2.15σ, P<10%)")
    ax.set_xticks(range(1, 6)); ax.set_xticklabels(METHOD_LABELS, fontsize=8.2)
    ax.set_ylabel("Min Depth-Adaptive Safety Index Z (capped at 10)", fontsize=9.6)
    ax.set_title("(d) Depth-Adaptive Standardized Safety Margin Z", fontsize=10.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper left"); ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout(pad=1.4)
    fig_path = os.path.join(out_dir, f"fig_v42_benchmark_{cohort_tag}.png")
    plt.savefig(fig_path, dpi=300)
    plt.close(fig)
    print(f"[Saved] {fig_path}", flush=True)


def plot_sample_pareto_front(pareto_objs: np.ndarray, knee_pos: int, case_id: str, out_path: str):
    """Plot 2D projection of 3-objective Pareto front with Knee-Point highlighted."""
    if pareto_objs is None or len(pareto_objs) < 2:
        return
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=300)
    sc = ax.scatter(
        pareto_objs[:, 1], pareto_objs[:, 0] * 100.0,
        c=pareto_objs[:, 2], cmap="viridis", s=45, alpha=0.88, edgecolors="#222222", lw=0.5,
        label="Pareto-Optimal Trajectories"
    )
    ax.scatter(
        pareto_objs[knee_pos, 1], pareto_objs[knee_pos, 0] * 100.0,
        marker="*", s=260, color="#E74C3C", edgecolors="black", lw=0.9, zorder=5,
        label="Selected TOPSIS Knee-Point (B5)"
    )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("f3: Accessibility & Deflection Index (mm-eq)", fontsize=9)
    ax.set_xlabel("f2: Intrapulmonary Trauma Index (mm-eq)", fontsize=10)
    ax.set_ylabel("f1: Analytical EM Risk Score (%)", fontsize=10)
    ax.set_title(f"3-Objective Pareto Front & Knee Selection ({case_id})", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
