"""
Innovation 2: Analytical 6-DoF EM Uncertainty Propagation & Depth-Adaptive
Rayleigh Chance-Constrained Collision Risk Modeling.

Mathematical formulation:
- Entry position error dp ~ N(0, (sigma_p^2 / 3) * I_3)  => 3D RMS = sigma_p
- Angular deflection (a1, a2) ~ N(0, (sigma_theta^2 / 2) * I_2) => angular RMS = sigma_theta
- At puncture depth s along needle axis u, each orthogonal lateral axis has variance:
      sigma_1D(s)^2 = sigma_p^2 / 3 + (s * sigma_theta)^2 / 2
- Lateral radial offset R(s) follows a Rayleigh distribution with scale sigma_1D(s):
      P(R(s) >= delta) = exp(-delta^2 / (2 * sigma_1D(s)^2))
- Standardized safety index along depth for obstacle class k:
      Z_k(p_e) = min_{s in [0, L_chk]} (d_k(s) - r_needle) / sigma_1D(s)
- Trajectory-level analytical collision probability upper bound across 5 obstacle classes:
      P_union(p_e) = 1 - prod_k (1 - exp(-max(Z_k, 0)^2 / 2))
"""
from typing import Dict
import numpy as np


def compute_lateral_sigma_1d(
    depth_s_mm: np.ndarray,
    sigma_p_mm: float,
    sigma_deg: float,
) -> np.ndarray:
    """Compute 1D orthogonal lateral dispersion sigma_1D(s) (mm) at depth s (mm)."""
    sigma_rad = np.radians(float(sigma_deg))
    var_pos = (float(sigma_p_mm) ** 2) / 3.0
    var_ang = 0.5 * ((depth_s_mm * sigma_rad) ** 2)
    return np.sqrt(np.maximum(var_pos + var_ang, 1e-8))


def evaluate_em_chance_constraints(
    p_bone: np.ndarray,
    p_med: np.ndarray,
    p_abd: np.ndarray,
    p_ves: np.ndarray,
    p_hu: np.ndarray,
    out_tum: np.ndarray,
    total_len: np.ndarray,
    t_vals_1d: np.ndarray,
    sigma_p_mm: float = 1.2,
    sigma_deg: float = 1.0,
    needle_radius_mm: float = 0.75,
    tip_exclude_mm: float = 4.0,
) -> Dict[str, np.ndarray]:
    """
    Vectorized analytical evaluation of depth-adaptive Z-margins and
    collision probability upper bounds for all N_cand candidate trajectories.
    """
    depth_mat = total_len[:, None] * t_vals_1d[None, :]
    sigma_1d = compute_lateral_sigma_1d(depth_mat, sigma_p_mm, sigma_deg)
    chk_mask = out_tum & (depth_mat <= np.maximum(total_len[:, None] - tip_exclude_mm, 0.0))

    def min_z_and_eff(dist_mat: np.ndarray):
        net_clear = dist_mat - needle_radius_mm
        z_mat = net_clear / sigma_1d
        min_z = np.where(chk_mask, z_mat, 999.0).min(axis=1)
        p_coll = np.where(min_z <= 0.0, 1.0, np.exp(-0.5 * (min_z ** 2)))
        return min_z.astype(np.float32), p_coll.astype(np.float32)

    z_bone, pb_bone = min_z_and_eff(p_bone)
    z_med, pb_med = min_z_and_eff(p_med)
    z_abd, pb_abd = min_z_and_eff(p_abd)
    z_ves, pb_ves = min_z_and_eff(p_ves)
    z_hu, pb_hu = min_z_and_eff(p_hu)

    surv = (1.0 - pb_bone) * (1.0 - pb_med) * (1.0 - pb_abd) * (1.0 - pb_ves) * (1.0 - pb_hu)
    p_union = np.clip(1.0 - surv, 0.0, 1.0).astype(np.float32)

    p_vital = 1.0 - (1.0 - pb_med) * (1.0 - pb_abd)
    p_struct = 1.0 - (1.0 - pb_bone) * (1.0 - pb_ves) * (1.0 - pb_hu)
    risk_em_weighted = np.clip(0.65 * p_vital + 0.35 * p_struct + 0.25 * p_union, 0.0, 1.25).astype(np.float32)

    return {
        "z_bone": z_bone,
        "z_med": z_med,
        "z_abd": z_abd,
        "z_ves": z_ves,
        "z_hu": z_hu,
        "z_vital": np.minimum(z_med, z_abd),
        "z_std": np.minimum(np.minimum(z_bone, z_ves), z_hu),
        "p_bone": pb_bone,
        "p_med": pb_med,
        "p_abd": pb_abd,
        "p_ves": pb_ves,
        "p_hu": pb_hu,
        "p_union": p_union,
        "risk_em_weighted": risk_em_weighted,
    }


def check_depth_adaptive_tier_mask(
    p_bone: np.ndarray,
    p_med: np.ndarray,
    p_abd: np.ndarray,
    p_ves: np.ndarray,
    p_hu: np.ndarray,
    out_tum: np.ndarray,
    total_len: np.ndarray,
    extrapulm_len: np.ndarray,
    t_vals_1d: np.ndarray,
    tier_cfg: dict,
    sigma_p_mm: float = 1.2,
    sigma_deg: float = 1.0,
    needle_radius_mm: float = 0.75,
    tip_exclude_mm: float = 4.0,
) -> np.ndarray:
    """
    Exact pointwise chance-constraint check:
      d_vital(s) >= r_needle + z_vital * sigma_1D(s) + buf_vital
      d_std(s)   >= r_needle + z_std   * sigma_1D(s) + buf_std
    """
    depth_mat = total_len[:, None] * t_vals_1d[None, :]
    sigma_1d = compute_lateral_sigma_1d(depth_mat, sigma_p_mm, sigma_deg)
    chk = out_tum & (depth_mat <= np.maximum(total_len[:, None] - tip_exclude_mm, 0.0))

    req_vital = needle_radius_mm + tier_cfg["z_vital"] * sigma_1d + tier_cfg["buf_vital_mm"]
    req_std = needle_radius_mm + tier_cfg["z_std"] * sigma_1d + tier_cfg["buf_std_mm"]

    ok_med = np.all((~chk) | (p_med >= req_vital), axis=1)
    ok_abd = np.all((~chk) | (p_abd >= req_vital), axis=1)
    ok_bone = np.all((~chk) | (p_bone >= req_std), axis=1)
    ok_ves = np.all((~chk) | (p_ves >= req_std), axis=1)
    ok_hu = np.all((~chk) | (p_hu >= req_std), axis=1)

    ok_len = (total_len <= tier_cfg["max_tot_mm"]) & (extrapulm_len <= tier_cfg["max_extra_mm"])
    return ok_med & ok_abd & ok_bone & ok_ves & ok_hu & ok_len
