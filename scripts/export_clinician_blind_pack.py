"""
Blinded Clinician Rating Pack Generator (LungNav v4.2).
Blinds B2_AxialOnly, B3_LitSemantic, B4_StaticDual_v32, B5_EM_UAP_v42 into Plan_A..D.
"""
import os
import csv
import json
import random
import argparse


METHODS_BLIND = ["B2_AxialOnly", "B3_LitSemantic", "B4_StaticDual_v32", "B5_EM_UAP_v42"]
PLAN_LABELS = ["Plan_A", "Plan_B", "Plan_C", "Plan_D"]


def main():
    parser = argparse.ArgumentParser(description="Generate Blinded Clinician Evaluation Pack")
    parser.add_argument("--traj_csv", required=True, help="Path to trajectories_v42_*.csv")
    parser.add_argument("--out_dir", default="clinician_blind_pack")
    parser.add_argument("--n_cases", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = random.Random(args.seed)

    by_case = {}
    with open(args.traj_csv, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            by_case.setdefault(r["Case"], {})[r["Method"]] = r

    all_cases = sorted(by_case.keys())
    priority = [c for c in ["lung_006", "lung_037", "lung_086", "lung_069", "lung_033"] if c in all_cases]
    others = [c for c in all_cases if c not in priority]
    rng.shuffle(others)
    selected = sorted((priority + others)[:min(args.n_cases, len(all_cases))])

    secret_rows = []
    sheet_rows = []
    render_dict = {}

    for c_idx, cid in enumerate(selected, 1):
        perm = METHODS_BLIND.copy()
        rng.shuffle(perm)
        anon_case = f"Case_{c_idx:02d}"
        render_dict[anon_case] = {"real_case": cid, "plans": {}}

        for plbl, mkey in zip(PLAN_LABELS, perm):
            rec = by_case[cid][mkey]
            secret_rows.append({
                "AnonCase": anon_case, "RealCase": cid, "PlanID": plbl, "TrueMethod": mkey
            })
            sheet_rows.append({
                "AnonCase": anon_case,
                "PlanID": plbl,
                "PathLength_mm": rec["Total_mm"],
                "LungLength_mm": rec["Lung_mm"],
                "SafetyScore_1to5": "",
                "FeasibilityScore_1to5": "",
                "OverallAccept_1to5": "",
                "ClinicallyAcceptable_Y_N": "",
                "Comments": "",
            })
            render_dict[anon_case]["plans"][plbl] = {
                "entry": [float(rec["Entry_R"]), float(rec["Entry_A"]), float(rec["Entry_S"])],
                "target": [float(rec["Target_R"]), float(rec["Target_A"]), float(rec["Target_S"])],
            }

    with open(os.path.join(args.out_dir, "blind_key_SECRET.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(secret_rows[0].keys()))
        w.writeheader(); w.writerows(secret_rows)

    with open(os.path.join(args.out_dir, "clinician_rating_sheet.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(sheet_rows[0].keys()))
        w.writeheader(); w.writerows(sheet_rows)

    with open(os.path.join(args.out_dir, "blind_render_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(render_dict, f, indent=2)

    print(f"[Generated] Blinded clinician pack for {len(selected)} cases -> {args.out_dir}")


if __name__ == "__main__":
    main()
