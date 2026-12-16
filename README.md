# LungNav v4.2 (EM-UAP)

**Physics-Decoupled and Electromagnetic Uncertainty-Aware Multi-Objective 3D Trajectory Planning for Percutaneous Lung Biopsy**

[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset: MSD Task06\_Lung](https://img.shields.io/badge/Dataset-MSD%20Task06__Lung%20(N%3D63)-orange.svg)](http://medicaldecathlon.com/)
[![3D Slicer Compatible](https://img.shields.io/badge/3D%20Slicer-Visualization%20%26%20MPR-blueviolet.svg)](https://www.slicer.org/)

> **EM-UAP v4.2** is an open-source, fully reproducible, physics-informed 3D trajectory planning and 6-DoF electromagnetic (EM) uncertainty verification framework for CT-guided percutaneous lung biopsy. It bridges the gap between deterministic geometric planners and real-world EM-navigated interventions by coupling noise-robust CT high-density extraction, analytical depth-adaptive Rayleigh chance constraints, and exact 3-objective Pareto-TOPSIS decision support.

<p align="center">
  <img src="assets/figures/Fig1_Framework_EM_UAP_v42.png" alt="EM-UAP v4.2 Framework" width="98%">
</p>

---

## Key Innovations

1. **Module 1 (M1) — Physics-Decoupled Adaptive Dual-Constraint Extraction (`core/adaptive_dual_constraint.py`)**
   - Estimates pure CT quantum noise $\sigma_{\text{noise}}$ via an unclipped in-plane 2nd-order Laplacian MAD inside chest-wall soft tissue (immune to fat/muscle bimodal anatomy).
   - Triggers lightweight physical-mm 3D Gaussian pre-filtering ($\sigma_{\text{mm}} \in [0.55, 0.72]\,\text{mm}$, per-axis cap $0.85$ voxels) strictly when $\sigma_{\text{noise}} > 22\,\text{HU}$, suppressing sharp-kernel quantum noise by **6.24×** and eliminating 3D 26-connectivity noise percolation.
   - Computes an unbiased skeletal muscle baseline $\mu_{\text{muscle}}$ on the denoised volume to calibrate $\tau_{\text{adapt}} = \mathrm{clip}(\mu_{\text{muscle}} + 125,\; 165,\; 225)\,\text{HU}$ with resolution-invariant 3D connected-component filtering ($V_{\min} = 8.0\,\text{mm}^3$).

2. **Module 2 (M2) — Analytical 6-DoF EM Depth-Adaptive Chance Constraints (`core/em_uncertainty_model.py`)**
   - Propagates entry positioning RMS error ($\sigma_p = 1.2\,\text{mm}$) and 2-DoF angular tracking error ($\sigma_\theta = 1.0^\circ$) along puncture depth $s \in [0, L]$:
     $$\sigma_{\text{1D}}(s) = \sqrt{\frac{\sigma_p^2}{3} + \frac{(s \cdot \sigma_\theta)^2}{2}}$$
   - Enforces tiered pointwise Rayleigh chance constraints $d_k(s) \ge r_{\text{needle}} + z_k\,\sigma_{\text{1D}}(s) + b_k$ and computes a closed-form union collision risk upper bound $P_{\text{union}}(\mathbf{p}_e)$ calibrated against 6-DoF Monte Carlo simulations (**Spearman $\rho = 0.868$**, **99.4%** within upper bound across 315 trajectories).

3. **Module 3 (M3) — Exact 3-Objective Pareto Front & TOPSIS Knee-Point Decision (`core/pareto_optimizer.py`)**
   - Simultaneously minimizes analytical EM collision risk ($f_1$), intrapulmonary trauma index ($f_2 = L_{\text{lung}} + 0.25\,\alpha_{\text{pleura}}$), and accessibility/deflection index ($f_3 = L_{\text{total}} + 0.40\,\beta_{\text{out}}$) via deterministic lexicographic non-dominated sorting.
   - Selects a balanced TOPSIS Knee-Point while supporting clinician-steerable preference profiles (e.g., *Safety-First*, *Trauma-Min*, *Access-Short*) without degrading the safety floor.

---

## Main Quantitative Results

### 1. Five-Method Benchmark on MSD Task06\_Lung ($N = 63$)

Audited against an identical, method-agnostic physical ground-truth obstacle mask (`180 HU`, $\ge 8.0\,\text{mm}^3$) under standard L2 EM error ($1.2\,\text{mm}, 1.0^\circ$) and degraded L3 EM error ($1.8\,\text{mm}, 1.5^\circ$, 400 Monte Carlo trials/case):

| Method | Dual-Safe Pass | L2 EM Safe (%) [Min] | L3 EM Safe (%) [Min] | L3 $\ge 90\%$ | Lung Path (mm) | Total Path (mm) | Pleura Angle ($^\circ$) | $p$ vs. B5 (L2 / L3) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **B1: Shortest Path** | 36.51% | 37.18 ± 45.11 [0.0] | 37.16 ± 43.25 [0.0] | 25.4% | 23.34 ± 16.47 | 66.27 ± 18.20 | 26.41 ± 15.47 | $5.02\times 10^{-10}$ / $2.72\times 10^{-10}$ |
| **B2: Axial-Only** | 93.65% | 87.19 ± 22.76 [0.0] | 81.63 ± 23.19 [0.0] | 50.8% | 28.57 ± 17.48 | 77.72 ± 25.91 | 33.19 ± 16.74 | $1.08\times 10^{-9}$ / $5.45\times 10^{-11}$ |
| **B3: Lit-Semantic** | 98.41% | 97.18 ± 13.77 [1.8] | 96.13 ± 13.95 [8.0] | 93.7% | 24.83 ± 16.35 | 74.76 ± 21.71 | 26.28 ± 16.55 | 0.028 / 0.672 |
| **B4: Static-Dual (v3.2)** | 100.00% | 98.23 ± 6.33 [54.5] | 95.87 ± 8.96 [45.8] | 87.3% | 26.20 ± 16.52 | 75.86 ± 20.70 | 28.67 ± 15.91 | $<0.001$ / $<0.001$ |
| **B5: EM-UAP (v4.2, Ours)** | **100.00%** | **99.68 ± 2.23 [82.2]** | **98.66 ± 4.92 [61.2]** | **98.4%** | **24.97 ± 17.44** | **73.95 ± 21.80** | **25.60 ± 17.18** | — |

<p align="center">
  <img src="assets/figures/Fig3_Benchmark_Calibration_MSD63.png" alt="Five-Method Benchmark and Calibration" width="95%">
</p>

### 2. 3D Slicer Anatomical Overlay & Along-Needle MPR Comparison

Representative narrow-corridor high-noise cases (`lung_033`, `lung_041`, `lung_092`) illustrating **+22.3 to +25.3 percentage-point L3 safety improvements** alongside shorter intrapulmonary traversal:

<p align="center">
  <img src="assets/figures/Fig2_Slicer_Showcase_Grid_Pro.png" alt="3D Slicer Multi-Case Comparison" width="95%">
</p>

### 3. Component-Wise Ablation, Uniform-Margin Rebuttal & Weight Sensitivity ($N = 63$)

- **M1 + M2 Synergy:** Adding M2 without M1 (`A2`) chokes Tier-1 feasibility to **77.8%** and inflates total needle length to **79.49 mm** due to high-noise CT percolation; pairing M1 + M2 + M3 (`B5`) restores Tier-1 feasibility to **90.5%** with **99.66%** L2 safety and **24.97 mm** lung path.
- **Depth-Adaptive vs. Uniform Conservative Margin (`B4-U`, 6.5/4.0 mm):** At matched L2 safety (99.66% vs. 99.67%, $p = 0.589$), `B5` significantly reduces **total trajectory length by −2.37 mm** ($p = 2.09\times 10^{-5}$) and **out-of-plane angle by −2.82°** ($p = 0.002$).
- **TOPSIS Weight Robustness:** Across 5 clinical preference profiles (`W0`–`W4`), L2 safety varies by only **0.04 pp** (`99.63%–99.67%`, invariant Min `80.0%`) while enabling targeted reduction of lung traversal (`W2`, $p = 3.64\times 10^{-4}$) or total needle length (`W3`, $p = 1.00\times 10^{-4}$).

<p align="center">
  <img src="assets/figures/Fig6_Ablation_Margin_Sensitivity_Pro.png" alt="Ablation, Uniform Margin Rebuttal, and Weight Sensitivity" width="98%">
</p>

### 4. Cross-Protocol Low-Dose Noise & HU Calibration-Drift Stress Test ($N = 20 \times 5$)

Across simulated low-dose noise ($\sigma = 35, 55\,\text{HU}$) and scanner HU drift ($+30\,\text{HU}$), `B5` maintains stable lung path length (**26.48–26.57 mm**, vs. B4 inflating to **35.08 mm**, $p = 0.003$) and **99.93%–99.97%** L2 safety on 19/20 cases (with a single ultra-thin-slice boundary case `lung_080` documented transparently).

<p align="center">
  <img src="assets/figures/Fig5_Physics_Adaptive_Stress_v42.png" alt="Physics Diagnostics and Cross-Protocol Stress Test" width="95%">
</p>

---

## Repository Structure

```text
LungNav-EM-UAP/
├── config.py                              # Global EM, adaptive HU, and Pareto configuration
├── core/
│   ├── adaptive_dual_constraint.py        # M1: Laplacian noise estimation, 3D pre-filter, muscle-anchored HU
│   ├── em_uncertainty_model.py            # M2: Depth-adaptive 6-DoF Rayleigh chance constraints
│   ├── pareto_optimizer.py                # M3: Exact lexicographic Pareto front & TOPSIS Knee-Point
│   ├── planner_engine.py                  # Unified 5-method benchmark engine (B1–B5)
│   └── ablation_engine.py                 # Ablation (A1–A3), Uniform Margin (B4-U), & sensitivity (W0–W4)
├── evaluation/
│   ├── monte_carlo_auditor.py             # Independent static & 6-DoF Monte Carlo physical auditor
│   └── stats_and_plots.py                 # Paired Wilcoxon, exact McNemar, Spearman calibration, plotting
├── scripts/
│   ├── run_benchmark_cohort.py            # 63-case five-method benchmark runner
│   ├── run_cross_protocol_stress.py       # 20-case x 5-protocol stress test runner
│   ├── run_ablation_and_sensitivity.py    # 63-case ablation, uniform-margin, & weight sensitivity runner
│   ├── export_clinician_blind_pack.py     # Double-blind clinician rating pack generator
│   ├── analyze_clinician_ratings.py       # ICC(2,1), Friedman, & Wilcoxon rating analyzer
│   ├── slicer_render_blind_pack.py        # 3D Slicer automated blinded slide renderer
│   ├── slicer_render_fig2_pro.py          # 3D Slicer 3D/MPR showcase renderer
│   └── compose_fig2_grid_pro.py           # 300-DPI Fig 2 3x3 grid compositor
├── tests/
│   ├── test_v4_pipeline_synthetic.py      # End-to-end synthetic phantom verification (core v4.2)
│   └── test_ablation_synthetic.py         # End-to-end synthetic phantom verification (ablation & sensitivity)
├── results/                               # Full reproducible CSV logs & summaries (MSD-63, Stress, Ablation)
└── assets/
    ├── figures/                           # Publication-ready 300-DPI PNG & vector PDF figures (Fig 1–6)
    └── tables/                            # Booktabs LaTeX source for Tables 1–6
```

---

## Quick Start

### 1. Environment Installation

```bash
git clone https://github.com/hanbaoyang1-ship-it/LungNav-EM-UAP.git
cd LungNav-EM-UAP
conda create -n lung_nav python=3.10 -y
conda activate lung_nav
pip install -r requirements.txt
```

### 2. Instant Self-Check (No External Dataset Required, ~5 Seconds)

Run both synthetic 3D thoracic phantom verification suites to verify noise-triggered 3D pre-filtering, protocol-drift tracking, exact Pareto front optimality, and full ablation output generation:

```bash
python tests/test_v4_pipeline_synthetic.py
python tests/test_ablation_synthetic.py
```

### 3. Dataset Preparation & Reproducing All Experiments

1. Download **MSD Task06\_Lung** (`imagesTr/` and `labelsTr/`) from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/).
2. Generate anatomical obstacle masks (`obs_bones.nii.gz`, `obs_mediastinum.nii.gz`, `obs_abdomen.nii.gz`, `obs_lung_vessels.nii.gz`, `lung_parenchyma.nii.gz`, `body_trunc.nii.gz`) using [TotalSegmentator](https://github.com/wasserth/TotalSegmentator).
3. Run the three full evaluation suites:

```bash
# 1) Five-method benchmark on MSD Task06_Lung (N = 63)
python scripts/run_benchmark_cohort.py \
  --images_dir ./data/Task06_Lung/imagesTr \
  --labels_dir ./data/Task06_Lung/labelsTr \
  --seg_root ./data/seg_masks \
  --out_dir ./results/msd63_benchmark \
  --cohort_tag MSD_63

# 2) Cross-protocol low-dose noise & HU drift stress test (N = 20 x 5)
python scripts/run_cross_protocol_stress.py \
  --images_dir ./data/Task06_Lung/imagesTr \
  --labels_dir ./data/Task06_Lung/labelsTr \
  --seg_root ./data/seg_masks \
  --out_dir ./results/cross_protocol_stress \
  --max_cases 20

# 3) Component ablation, uniform conservative margin rebuttal, & TOPSIS weight sensitivity (N = 63)
python scripts/run_ablation_and_sensitivity.py \
  --images_dir ./data/Task06_Lung/imagesTr \
  --labels_dir ./data/Task06_Lung/labelsTr \
  --seg_root ./data/seg_masks \
  --out_dir ./results/ablation_sensitivity \
  --cohort_tag MSD_63
```

### 4. 3D Slicer Visualization & Blinded Clinician Evaluation

- **3D & Along-Needle MPR Showcase (`Fig 2`):** Edit the local data directories at the top of `scripts/slicer_render_fig2_pro.py`, execute it inside the **3D Slicer** Python Console (`Ctrl + 3`), then stitch the grid with `python scripts/compose_fig2_grid_pro.py`.
- **Blinded Clinician Rating Pack:** Run `python scripts/export_clinician_blind_pack.py --traj_csv results/msd63_benchmark/trajectories_v42_MSD_63.csv --out_dir clinician_blind_pack` to generate randomized `Plan_A`–`Plan_D` rating sheets and Slicer render manifests.

---

## Citation

If you find this code, experimental benchmark, or uncertainty-aware formulation helpful in your work, please cite:

```bibtex
@software{lungnav_em_uap_2026,
  title   = {LungNav v4.2 (EM-UAP): Physics-Decoupled and Electromagnetic Uncertainty-Aware Multi-Objective 3D Trajectory Planning for Percutaneous Lung Biopsy},
  author  = {Your Name},
  year    = {2026},
  version = {4.2.0},
  url     = {https://github.com/hanbaoyang1-ship-it/LungNav-EM-UAP}
}
```

## License

This project is released under the [MIT License](LICENSE). All patient CT scans belong to the public [Medical Segmentation Decathlon (MSD Task06\_Lung)](http://medicaldecathlon.com/) dataset under its respective CC-BY-SA 4.0 license; no raw patient imaging volumes are redistributed in this repository.

