"""
Independent Physical Auditor & 6-DoF EM / Respiratory Monte Carlo Simulator.
"""
from typing import Dict
import numpy as np


def run_mc_6dof(
    p_e: np.ndarray,
    target: np.ndarray,
    obs_dual_kji: np.ndarray,
    obs_vital_kji: np.ndarray,
    tum_kji: np.ndarray,
    M_ras2ijk: np.ndarray,
    sigma_p_mm: float = 1.2,
    sigma_deg: float = 1.0,
    sigma_z_mm: float = 0.0,
    n_mc: int = 500,
    rng: np.random.Generator = None,
    tip_exclude_mm: float = 4.0,
) -> Dict[str, float]:
    """Simulate 6-DoF EM tracking errors + SI respiratory tumor motion."""
    rng = rng or np.random.default_rng(2026)
    Z, Y, X = obs_dual_kji.shape
    vec = target - p_e
    L = float(np.linalg.norm(vec))
    u = vec / max(L, 1e-6)
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    v1 = np.cross(u, ref); v1 /= np.linalg.norm(v1)
    v2 = np.cross(u, v1); v2 /= np.linalg.norm(v2)

    dp = rng.normal(0.0, sigma_p_mm / np.sqrt(3.0), size=(n_mc, 3)) if sigma_p_mm > 0 else np.zeros((n_mc, 3))
    if sigma_deg > 0:
        sig_rad = np.radians(sigma_deg) / np.sqrt(2.0)
        ax = rng.normal(0.0, sig_rad, size=n_mc)
        ay = rng.normal(0.0, sig_rad, size=n_mc)
        theta = np.sqrt(ax**2 + ay**2)
        phi = np.arctan2(ay, ax)
        u_pert = (
            np.cos(theta)[:, None] * u[None, :] +
            np.sin(theta)[:, None] * (np.cos(phi)[:, None] * v1[None, :] + np.sin(phi)[:, None] * v2[None, :])
        )
    else:
        u_pert = np.repeat(u[None, :], n_mc, axis=0)

    p_e_pert = p_e[None, :] + dp
    p_tip_pert = p_e_pert + L * u_pert
    dz = rng.normal(0.0, sigma_z_mm, size=n_mc) if sigma_z_mm > 0 else np.zeros(n_mc)

    tip_rel = p_tip_pert.copy()
    tip_rel[:, 2] -= dz
    tip_ijk = np.rint(tip_rel @ M_ras2ijk[:3, :3].T + M_ras2ijk[:3, 3]).astype(np.int32)
    in_b = (
        (tip_ijk[:, 0] >= 0) & (tip_ijk[:, 0] < X) &
        (tip_ijk[:, 1] >= 0) & (tip_ijk[:, 1] < Y) &
        (tip_ijk[:, 2] >= 0) & (tip_ijk[:, 2] < Z)
    )
    ti = np.clip(tip_ijk[:, 0], 0, X - 1)
    tj = np.clip(tip_ijk[:, 1], 0, Y - 1)
    tk = np.clip(tip_ijk[:, 2], 0, Z - 1)
    hit_target = in_b & (tum_kji[tk, tj, ti] > 0)

    shifted_target = np.repeat(target[None, :], n_mc, axis=0)
    shifted_target[:, 2] += dz
    tre = np.linalg.norm(p_tip_pert - shifted_target, axis=1)

    n_steps = max(40, int(np.ceil(L / 0.75)) + 1)
    ds = np.linspace(0.0, L, n_steps)
    pts_ras = p_e_pert[:, None, :] + ds[None, :, None] * u_pert[:, None, :]
    pts_ijk = np.rint(pts_ras @ M_ras2ijk[:3, :3].T + M_ras2ijk[:3, 3]).astype(np.int32)
    ri = np.clip(pts_ijk[:, :, 0], 0, X - 1)
    rj = np.clip(pts_ijk[:, :, 1], 0, Y - 1)
    rk = np.clip(pts_ijk[:, :, 2], 0, Z - 1)

    chk = (ds[None, :] <= max(L - tip_exclude_mm, 0.0)) & (~(tum_kji[rk, rj, ri] > 0))
    coll_all = np.any((obs_dual_kji[rk, rj, ri] > 0) & chk, axis=1)
    coll_vital = np.any((obs_vital_kji[rk, rj, ri] > 0) & chk, axis=1)

    safe_all = ~coll_all
    safe_vital = ~coll_vital
    overall = safe_all & hit_target

    return {
        "MC_Safe_pct": round(float(safe_all.mean() * 100.0), 2),
        "MC_VitalSafe_pct": round(float(safe_vital.mean() * 100.0), 2),
        "MC_Hit_pct": round(float(hit_target.mean() * 100.0), 2),
        "MC_Overall_pct": round(float(overall.mean() * 100.0), 2),
        "MC_EmpColl_pct": round(float(coll_all.mean() * 100.0), 2),
        "MC_MeanTRE_mm": round(float(tre.mean()), 3),
        "MC_P95TRE_mm": round(float(np.percentile(tre, 95)), 3),
    }


def audit_trajectory_static(
    p_e: np.ndarray,
    target: np.ndarray,
    ct_kji: np.ndarray,
    obs_organs_kji: np.ndarray,
    obs_hu_ref_kji: np.ndarray,
    tum_kji: np.ndarray,
    M_ras2ijk: np.ndarray,
) -> Dict[str, float]:
    """Static deterministic physical audit along nominal needle trajectory (0.5 mm step)."""
    Z, Y, X = ct_kji.shape
    vec = target - p_e
    L = float(np.linalg.norm(vec))
    u = vec / max(L, 1e-6)
    ns = max(12, int(np.ceil(L / 0.5)) + 1)
    ds = np.linspace(0.0, L, ns)
    pts = p_e[None, :] + ds[:, None] * u[None, :]
    ijks = np.rint(pts @ M_ras2ijk[:3, :3].T + M_ras2ijk[:3, 3]).astype(np.int32)
    ii = np.clip(ijks[:, 0], 0, X - 1)
    jj = np.clip(ijks[:, 1], 0, Y - 1)
    kk = np.clip(ijks[:, 2], 0, Z - 1)

    non_tum = ~(tum_kji[kk, jj, ii] > 0)
    hu_vals = ct_kji[kk, jj, ii]
    max_hu = float(hu_vals[non_tum].max()) if np.any(non_tum) else 0.0
    org_hit = int(np.any((obs_organs_kji[kk, jj, ii] > 0) & non_tum))
    hu_hit_pts = int(np.sum((obs_hu_ref_kji[kk, jj, ii] > 0) & non_tum))
    dual_pass = int((org_hit == 0) and (hu_hit_pts == 0))

    return {
        "RawMaxHU": round(max_hu, 1),
        "OrganHit": org_hit,
        "HiddenHUHit": int((org_hit == 0) and (hu_hit_pts > 0)),
        "DualSafePass": dual_pass,
    }
