"""
Statistical Analysis for Completed Blinded Clinician Rating Sheets (LungNav v4.2).
Computes ICC(2,1), Friedman test, and pairwise Wilcoxon signed-rank tests vs. B5_EM_UAP_v42.
"""
import csv
import argparse
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon


def compute_icc_2_1(ratings_matrix: np.ndarray) -> float:
    n, k = ratings_matrix.shape
    if k < 2 or n < 2:
        return float("nan")
    grand_mean = ratings_matrix.mean()
    ss_total = np.sum((ratings_matrix - grand_mean) ** 2)
    row_means = ratings_matrix.mean(axis=1, keepdims=True)
    col_means = ratings_matrix.mean(axis=0, keepdims=True)
    ss_rows = k * np.sum((row_means - grand_mean) ** 2)
    ss_cols = n * np.sum((col_means - grand_mean) ** 2)
    ss_err = ss_total - ss_rows - ss_cols

    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n
    return float((ms_rows - ms_err) / denom) if abs(denom) > 1e-12 else float("nan")


def main():
    parser = argparse.ArgumentParser(description="Unblind & Analyze Clinician Ratings")
    parser.add_argument("--secret_key", required=True)
    parser.add_argument("--rater_csvs", nargs="+", required=True)
    args = parser.parse_args()

    key_map = {}
    with open(args.secret_key, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            key_map[(r["AnonCase"], r["PlanID"])] = (r["RealCase"], r["TrueMethod"])

    methods = ["B2_AxialOnly", "B3_LitSemantic", "B4_StaticDual_v32", "B5_EM_UAP_v42"]
    all_raters = []
    for path in args.rater_csvs:
        rmap = {}
        with open(path, "r", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                real_case, mkey = key_map[(r["AnonCase"], r["PlanID"])]
                rmap[(real_case, mkey)] = {
                    "Safety": float(r["SafetyScore_1to5"]),
                    "Feas": float(r["FeasibilityScore_1to5"]),
                    "Overall": float(r["OverallAccept_1to5"]),
                    "Accept": 1.0 if str(r["ClinicallyAcceptable_Y_N"]).strip().upper().startswith("Y") else 0.0,
                }
        all_raters.append(rmap)

    cases = sorted(set(rc for rc, _ in all_raters[0].keys()))
    print(f"=== Blinded Clinician Evaluation Analysis | N={len(cases)} cases | K={len(all_raters)} raters ===")

    for metric in ["Safety", "Feas", "Overall", "Accept"]:
        print(f"\n--- Metric: {metric} ---")
        by_m = {m: [] for m in methods}
        mat_items = []
        for c in cases:
            for m in methods:
                vals = [rt[(c, m)][metric] for rt in all_raters]
                by_m[m].append(float(np.mean(vals)))
                mat_items.append(vals)

        if len(all_raters) >= 2 and metric != "Accept":
            icc = compute_icc_2_1(np.array(mat_items, dtype=float))
            print(f"  Inter-rater ICC(2,1) = {icc:.3f}")

        stat_f, p_f = friedmanchisquare(*(by_m[m] for m in methods))
        print(f"  Friedman test: chi2={stat_f:.2f}, p={p_f:.3e}")

        b5_arr = np.array(by_m["B5_EM_UAP_v42"])
        for m in methods:
            arr = np.array(by_m[m])
            if m != "B5_EM_UAP_v42":
                try:
                    _, pw = wilcoxon(b5_arr, arr)
                    p_str = f"p={pw:.3e}"
                except Exception:
                    p_str = "p=N/A"
            else:
                p_str = "-"
            if metric == "Accept":
                print(f"  {m:<19}: {arr.mean()*100:5.1f}% ({p_str})")
            else:
                print(f"  {m:<19}: {arr.mean():.2f} ± {arr.std():.2f} | med={np.median(arr):.2f} ({p_str})")


if __name__ == "__main__":
    main()
