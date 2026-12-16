"""
Global configuration for LungNav v4.2 (EM-UAP: Electromagnetic Uncertainty-Aware
and Physics-Decoupled Adaptive Dual-Constraint 3D Lung Biopsy Trajectory Planning).
Target Journals: IJCARS / CMPB / Medical Physics / IJMRCAS (CAS Tier 2-3).
"""
from dataclasses import dataclass, field
from typing import Tuple, List


@dataclass
class EMUncertaintyConfig:
    """Nominal 6-DoF electromagnetic tracking error model (e.g., NDI Aurora)."""
    sigma_p_mm: float = 1.2          # 3D position RMS error (mm)
    sigma_deg: float = 1.0           # 2-DoF angular RMS error (deg)
    needle_radius_mm: float = 0.75   # 18G biopsy needle outer radius (~0.64-0.75 mm)

    # Chance-constraint Rayleigh Z-factors per tier:
    # P_2D_tail = exp(-z^2 / 2): z=2.80 -> 2.0%, z=2.15 -> 9.9%, z=1.65 -> 25.6%
    tiers: List[dict] = field(default_factory=lambda: [
        {
            "name": "Tier1_Strict",
            "z_vital": 2.80, "buf_vital_mm": 2.0,   # Mediastinum / Abdomen
            "z_std": 2.15,   "buf_std_mm": 0.5,     # Bone / Pulmonary Vessels / High-HU
            "max_tot_mm": 125.0, "max_extra_mm": 70.0, "max_pleura_deg": 65.0,
        },
        {
            "name": "Tier2_Moderate",
            "z_vital": 2.15, "buf_vital_mm": 1.2,
            "z_std": 1.65,   "buf_std_mm": 0.2,
            "max_tot_mm": 135.0, "max_extra_mm": 85.0, "max_pleura_deg": 75.0,
        },
        {
            "name": "Tier3_Relaxed",
            "z_vital": 1.50, "buf_vital_mm": 0.5,
            "z_std": 1.00,   "buf_std_mm": 0.0,
            "max_tot_mm": 145.0, "max_extra_mm": 100.0, "max_pleura_deg": 90.0,
        },
    ])


@dataclass
class AdaptiveHUConfig:
    """
    v4.2 Physics-Decoupled Protocol- & Resolution-Invariant High-Density Extraction:
    1) Laplacian 2nd-order MAD estimates pure CT quantum noise sigma_noise.
    2) If sigma_noise > noise_trigger_hu, applies lightweight physical-mm 3D Gaussian
       pre-filtering to eliminate 3D noise percolation in sharp-kernel / low-dose CT
       while preserving >=2-3 mm calcifications and enhanced vessels.
    3) Measures unbiased muscle baseline mu_muscle on denoised CT (eliminates
       high-noise truncation bias) and sets tau_adapt = clip(mu_muscle + muscle_offset_hu).
    4) Applies physical-volume 3D connected-component filtering (mm^3).
    """
    noise_trigger_hu: float = 22.0     # Trigger 3D pre-smoothing above this quantum noise
    smooth_min_mm: float = 0.55        # Minimum physical Gaussian sigma (mm) when triggered
    smooth_max_mm: float = 0.72        # Maximum physical Gaussian sigma (mm) (protects small vessels)
    smooth_max_vox: float = 0.85       # Per-axis voxel sigma cap (prevents over-blur on thin slices)
    muscle_offset_hu: float = 125.0    # Offset above unbiased muscle baseline (~50+125=175 HU clean)
    hu_min_clamp: float = 165.0        # Lower physiological safety clamp
    hu_max_clamp: float = 225.0        # Upper physiological safety clamp (tracks +30/+40 HU shift)
    min_phys_vol_mm3: float = 8.0      # Tightened resolution-invariant volume (catches thin-slice plaques)
    min_voxels_floor: int = 4          # Absolute lower voxel floor for thick slices
    # Reference baselines (B4 v3.2 fixed baseline & unbiased GT physical audit)
    fixed_ref_hu: float = 180.0
    fixed_ref_voxels: int = 10
    gt_audit_smooth_mm: float = 0.65   # Mild smoothing for GT audit only on noisy scans (>22 HU)


@dataclass
class ParetoConfig:
    """3-objective Pareto optimization & TOPSIS Knee-Point selection."""
    pleura_weight_mm_per_deg: float = 0.25
    outplane_weight_mm_per_deg: float = 0.40
    knee_weights: Tuple[float, float, float] = (0.45, 0.30, 0.25)


@dataclass
class BenchmarkPaths:
    images_dir: str = "./data/Task06_Lung/imagesTr"
    labels_dir: str = "./data/Task06_Lung/labelsTr"
    seg_root: str = "./data/seg_masks"
    out_dir: str = "./results/msd63_benchmark"
