"""
Publication-Grade 3x3 Fig 2 Grid Compositor (LungNav v4.2 Pro).
Features:
  1) Automatic 4:3 center-cropping of wide Slicer screenshots -> eliminates row whitespace.
  2) Subfigure labels (a)-(i) in crisp top-left badges.
  3) Quantitative per-panel metric badges (L3 Safety % & Lung Path mm) directly on MPR panels.
  4) Unified vector color legend bar at the bottom for all trajectories & anatomical structures.

Can be executed EITHER in normal Python OR inside 3D Slicer Python Console:
  exec(open(r"/path/to/LungNav-EM-UAP/scripts/compose_fig2_grid_pro.py", encoding="utf-8").read())
"""
import os
import argparse
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

DEFAULT_BASE = r"./slicer_outputs"

CASES_META = [
    (
        "lung_033",
        "Case 1: lung_033\n(High-Noise, σ = 58.7 HU)\nΔL3: +22.3 pp | Lung −17.2 mm",
        "B4: L3 = 76.5% | Lung = 41.3 mm",
        "B5: L3 = 98.8% | Lung = 24.1 mm",
    ),
    (
        "lung_041",
        "Case 2: lung_041\n(High-Noise, σ = 67.8 HU)\nΔL3: +24.3 pp | Lung −8.7 mm",
        "B4: L3 = 75.8% | Lung = 26.8 mm",
        "B5: L3 = 100.0% | Lung = 18.2 mm",
    ),
    (
        "lung_092",
        "Case 3: lung_092\n(Narrow Rib Corridor)\nΔL3: +25.3 pp",
        "B4: L3 = 72.8% | Lung = 48.6 mm",
        "B5: L3 = 98.0% | Lung = 69.3 mm",
    ),
]


def crop_to_aspect(img: Image.Image, target_aspect: float = 4.0 / 3.0) -> Image.Image:
    """Center-crop wide Slicer capture to clean 4:3 aspect ratio without distorting anatomy."""
    w, h = img.size
    cur_aspect = w / max(h, 1)
    if cur_aspect > target_aspect:
        new_w = int(round(h * target_aspect))
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    elif cur_aspect < target_aspect:
        new_h = int(round(w / target_aspect))
        top = (h - new_h) // 2
        return img.crop((0, top, w, top + new_h))
    return img


def build_grid(raw_dir: str, out_png: str, mpr_plane: str = "MPR1"):
    avail = [item for item in CASES_META if os.path.exists(os.path.join(raw_dir, item[0], f"{item[0]}_3D_Overlay.png"))]
    if not avail:
        raise FileNotFoundError(f"No rendered images found in: {raw_dir}")

    n_rows = len(avail)
    fig, axes = plt.subplots(n_rows, 3, figsize=(13.2, 3.45 * n_rows + 0.75), dpi=300)
    if n_rows == 1:
        axes = [axes]

    col_titles = [
        "3D Anatomical Trajectory Overlay",
        "Along-Needle MPR: B4 Static-Dual (v3.2)",
        "Along-Needle MPR: B5 EM-UAP (v4.2 Proposed)",
    ]
    sub_letters = ["(a)", "(b)", "(c)", "(d)", "(e)", "(f)", "(g)", "(h)", "(i)"]

    for r_idx, (cid, row_lbl, b4_badge, b5_badge) in enumerate(avail):
        paths = [
            os.path.join(raw_dir, cid, f"{cid}_3D_Overlay.png"),
            os.path.join(raw_dir, cid, f"{cid}_B4_StaticDual_v32_{mpr_plane}.png"),
            os.path.join(raw_dir, cid, f"{cid}_B5_EM_UAP_v42_{mpr_plane}.png"),
        ]
        badges = [None, b4_badge, b5_badge]
        badge_colors = [None, "#9C561B", "#145A32"]
        badge_bg = [None, "#FFF4E5", "#E8F8F0"]

        for c_idx, p in enumerate(paths):
            ax = axes[r_idx][c_idx]
            im = crop_to_aspect(Image.open(p), target_aspect=4.0 / 3.0)
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#222222")
                sp.set_linewidth(1.0)

            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=10.5, fontweight="bold", pad=8, color="#102A43")
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=9.0, fontweight="bold", labelpad=8, color="#102A43")

            # Crisp subfigure badge (a)-(i) in top-left
            letter = sub_letters[r_idx * 3 + c_idx]
            ax.text(
                0.025, 0.965, letter, transform=ax.transAxes,
                ha="left", va="top", fontsize=9.5, fontweight="bold", color="#111111",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#333333", lw=0.8, alpha=0.92)
            )

            # Quantitative metric callout pill at bottom-right of MPR panels
            if badges[c_idx] is not None:
                ax.text(
                    0.975, 0.035, badges[c_idx], transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=8.0, fontweight="bold", color=badge_colors[c_idx],
                    bbox=dict(boxstyle="round,pad=0.25", fc=badge_bg[c_idx], ec=badge_colors[c_idx], lw=0.8, alpha=0.93)
                )

    # Unified publication legend strip at the bottom
    legend_handles = [
        patches.Patch(facecolor="#E02E9E", edgecolor="#222222", label="B3 Lit-Semantic"),
        patches.Patch(facecolor="#F58C0D", edgecolor="#222222", label="B4 Static-Dual (v3.2)"),
        patches.Patch(facecolor="#19DB73", edgecolor="#222222", label="B5 EM-UAP (v4.2 Proposed)"),
        patches.Patch(facecolor="#FFE019", edgecolor="#222222", label="Target Tumor"),
        patches.Patch(facecolor="#337AEB", edgecolor="#222222", label="Pulmonary Vessels"),
        patches.Patch(facecolor="#D1292E", edgecolor="#222222", label="Mediastinum"),
        patches.Patch(facecolor="#E0D6BF", edgecolor="#222222", alpha=0.65, label="Ribs / Bones (Semi-Transparent)"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", ncol=7, fontsize=8.0,
        frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1",
        bbox_to_anchor=(0.5, 0.005)
    )

    plt.tight_layout(rect=[0.0, 0.045, 1.0, 1.0], pad=0.6, h_pad=0.7, w_pad=0.5)
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.savefig(out_png.replace(".png", ".pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] Publication Fig 2 Grid -> {out_png} & .pdf")


if __name__ == "__main__":
    default_raw = os.path.join(DEFAULT_BASE, "rendered_raw_pro") if os.path.exists(DEFAULT_BASE) else "rendered_raw_pro"
    default_out = os.path.join(DEFAULT_BASE, "Fig2_Slicer_Showcase_Grid_Pro.png") if os.path.exists(DEFAULT_BASE) else "Fig2_Slicer_Showcase_Grid_Pro.png"

    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_dir", default=default_raw)
    parser.add_argument("--out", default=default_out)
    parser.add_argument("--plane", default="MPR1", choices=["MPR1", "MPR2"])
    args, _ = parser.parse_known_args()
    build_grid(args.raw_dir, args.out, mpr_plane=args.plane)
