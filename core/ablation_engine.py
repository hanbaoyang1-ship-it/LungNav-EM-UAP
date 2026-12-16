"""
Route-A Supplemental Ablation, Uniform-Margin Rebuttal, and TOPSIS Weight
Sensitivity Engine for LungNav v4.2 (Target: CAS Tier 2 - CMPB / Medical Physics).

Evaluates 6 structured method variants + 5 TOPSIS clinical preference profiles
in a SINGLE shared preprocessing pass (1x EDT, 1x ray-casting per CT scan):

  [Component-wise Ablation & External Margin Comparison]
  1) B4_StaticDual_v32 : Baseline (Fixed HU>180, Static 5/2mm margins, Scalar exp sum)
  2) A1_AdaptHU_Only   : +Module 1 ONLY (v4.2 Physics-Decoupled Adaptive HU + Static margins + Scalar)
  3) A2_DepthEM_Only   : +Module 2 ONLY (Fixed HU>180 + Depth-Adaptive Rayleigh EM + Scalar)
  4) A3_NoPareto_Scalar: +Modules 1+2 (Adaptive HU + Depth-Adaptive EM + Linear Scalar on F)
  5) B4U_UniformMargin : External Rebuttal Baseline (Adaptive HU + Uniform Conservative 6.5/4.0mm
                         margins + Pareto-TOPSIS) -- isolates Depth-Adaptive vs. Uniform Margin!
  6) B5_EM_UAP_v42     : Full Proposed Method (+Modules 1+2+3, exact match to main benchmark)

  [TOPSIS Preference Weight Sensitivity on Exact Pareto Front P*]
  - W0_Balanced   : (0.45, 0.30, 0.25) [Default B5]
  - W1_SafetyFirst: (0.70, 0.15, 0.15) [Risk-averse]
  - W2_TraumaMin  : (0.25, 0.55, 0.20) [Emphysema / pneumothorax-averse]
  - W3_AccessShort: (0.25, 0.20, 0.55) [Ergonomics / short-needle]
  - W4_Equal      : (0.333, 0.333, 0.334) [Unweighted]
"""
import time
from typing import Dict, Tuple, Any, List
import numpy as np

from config import EMUncertaintyConfig, AdaptiveHUConfig, ParetoConfig
from core.adaptive_dual_constraint import (
    compute_edt_mm,
    cc_filter_by_voxels,
    extract_adaptive_high_hu_mask,
    build_unbiased_gt_high_hu_audit_mask,
)
from core.em_uncertainty_model import (
    evaluate_em_chance_constraints,
    check_depth_adaptive_tier_mask,
)
from core.pareto_optimizer import select_pareto_knee
from core.planner_engine import (
    norm01,
    extract_target_ras,
    _erode_body_shell,
    _smooth_lung_gradients,
)

ABLATION_ORDER: List[str] = [
    "B4_StaticDual_v32",
    "A1_AdaptHU_Only",
    "A2_DepthEM_Only",
    "A3_NoPareto_Scalar",
    "B4U_UniformMargin",
    "B5_EM_UAP_v42",
]

WEIGHT_PROFILES: Dict[str, Tuple[float, float, float]] = {
    "W0_Balanced":    (0.45, 0.30, 0.25),
    "W1_SafetyFirst": (0.70, 0.15, 0.15),
    "W2_TraumaMin":   (0.25, 0.55, 0.20),
    "W3_AccessShort": (0.25, 0.20, 0.55),
    "W4_Equal":       (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
}

# Uniform Conservative Static Margin Tiers (matches B5 deep-segment ~90mm safety uniformly)
UNIFORM_CONSERVATIVE_TIERS = [
    {"name": "Tier1_Strict",   "vital_mm": 6.5, "std_mm": 4.0, "max_tot_mm": 125.0, "max_extra_mm": 70.0, "max_pleura_deg": 65.0},
    {"name": "Tier2_Moderate", "vital_mm": 5.0, "std_mm": 3.0, "max_tot_mm": 135.0, "max_extra_mm": 85.0, "max_pleura_deg": 75.0},
    {"name": "Tier3_Relaxed",  "vital_mm": 3.5, "std_mm": 2.0, "max_tot_mm": 145.0, "max_extra_mm": 100.0, "max_pleura_deg": 90.0},
]


def _run_b4_static_tiered(
    min_med, min_abd, min_ves, min_bone, min_hu, min_sem,
    total_len, extrapulm_len, lung_len, outplane_deg, get_pleura_fn
) -> Tuple[int, str]:
    """Exact B4 static dual-constraint tiered filter + scalar exponential weighted sum."""
    tiers = [
        ("Tier1_Strict",   5.0, 2.0, 2.0, 2.0, 65.0, 120.0),
        ("Tier2_Moderate", 4.0, 1.5, 1.5, 1.5, 80.0, 135.0),
        ("Tier3_Relaxed",  2.5, 1.0, 1.0, 1.0, 95.0, 145.0),
    ]
    sel_tier = "Fallback"
    sel_mask = None
    for tname, mt, vt, bt, ht, em, tm in tiers:
        m = (
            (total_len <= tm) & (extrapulm_len <= em) &
            (min_med >= mt) & (min_abd >= mt) &
            (min_ves >= vt) & (min_bone >= bt) & (min_hu >= ht)
        )
        if np.any(m):
            sel_tier = tname
            sel_mask = m
            break

    if sel_mask is not None and np.any(sel_mask):
        pre = np.where(sel_mask)[0]
        pl = np.array([get_pleura_fn(int(i)) for i in pre])
        keep = pl <= 65.0
        if not np.any(keep):
            keep = pl <= 75.0
            if np.any(keep):
                sel_tier = sel_tier + "_PlRelax"
        if not np.any(keep):
            keep = np.ones(len(pre), dtype=bool)
            sel_tier = sel_tier + "_PlRelax"
        f_idx = pre[keep]
        pl_f = pl[keep]
        min_vital = np.minimum(min_med[f_idx], min_abd[f_idx])
        f_risk = (
            0.45 * np.exp(-min_vital / 6.0) +
            0.30 * np.exp(-min_ves[f_idx] / 4.0) +
            0.25 * np.exp(-np.minimum(min_bone[f_idx], min_hu[f_idx]) / 4.0)
        )
        score = (
            0.35 * norm01(f_risk) +
            0.25 * norm01(total_len[f_idx]) +
            0.20 * norm01(lung_len[f_idx]) +
            0.10 * norm01(pl_f) +
            0.10 * norm01(outplane_deg[f_idx])
        )
        return int(f_idx[np.argmin(score)]), sel_tier
    return int(np.argmax(np.minimum(min_sem, min_hu))), "Fallback"


def _select_depth_em_feasible(
    p_bone, p_med, p_abd, p_ves, p_hu, out_tum,
    total_len, extrapulm_len, t_vals_1d, em_cfg: EMUncertaintyConfig, get_pleura_fn
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Run tiered depth-adaptive Rayleigh 6-DoF EM chance-constraint filtering."""
    for tier_cfg in em_cfg.tiers:
        mask = check_depth_adaptive_tier_mask(
            p_bone, p_med, p_abd, p_ves, p_hu, out_tum,
            total_len, extrapulm_len, t_vals_1d, tier_cfg,
            sigma_p_mm=em_cfg.sigma_p_mm,
            sigma_deg=em_cfg.sigma_deg,
            needle_radius_mm=em_cfg.needle_radius_mm,
        )
        if np.any(mask):
            pre = np.where(mask)[0]
            pl = np.array([get_pleura_fn(int(i)) for i in pre])
            keep = pl <= tier_cfg["max_pleura_deg"]
            if np.any(keep):
                return pre[keep], pl[keep], tier_cfg["name"]
            else:
                return pre, pl, tier_cfg["name"] + "_PlRelax"
    return np.array([], dtype=np.int32), np.array([], dtype=np.float64), "Fallback"


def plan_ablation_and_sensitivity(
    ct_kji: np.ndarray,
    tumor_kji: np.ndarray,
    bones_kji: np.ndarray,
    med_kji: np.ndarray,
    abd_kji: np.ndarray,
    vessels_kji: np.ndarray,
    lung_kji: np.ndarray,
    body_kji: np.ndarray,
    M_ijk2ras: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
    em_cfg: EMUncertaintyConfig = None,
    hu_cfg: AdaptiveHUConfig = None,
    pareto_cfg: ParetoConfig = None,
    max_cand_3d: int = 6000,
    n_steps: int = 240,
) -> Dict[str, Any]:
    """
    Single-pass shared geometric engine for all 6 ablation/margin variants
    and all 5 TOPSIS preference weight profiles.
    """
    em_cfg = em_cfg or EMUncertaintyConfig()
    hu_cfg = hu_cfg or AdaptiveHUConfig()
    pareto_cfg = pareto_cfg or ParetoConfig()

    t_start = time.time()
    Z_dim, Y_dim, X_dim = ct_kji.shape
    M_ras2ijk = np.linalg.inv(M_ijk2ras)
    M_norm_ijk2ras = M_ras2ijk[:3, :3].T

    target_ras, tumor_vol_cm3 = extract_target_ras(tumor_kji, M_ijk2ras, spacing_xyz)

    # 1. Fixed v3.2 HU, v4.2 Adaptive HU, and Unbiased GT Audit HU
    obs_hu_fixed_raw = ((ct_kji > hu_cfg.fixed_ref_hu) & (body_kji > 0) & (tumor_kji == 0)).astype(np.uint8)
    obs_hu_fixed = cc_filter_by_voxels(obs_hu_fixed_raw, min_voxels=hu_cfg.fixed_ref_voxels)
    del obs_hu_fixed_raw

    obs_hu_adapt, hu_diag = extract_adaptive_high_hu_mask(
        ct_kji, body_kji, lung_kji, bones_kji, med_kji, tumor_kji, spacing_xyz,
        noise_trigger_hu=hu_cfg.noise_trigger_hu,
        smooth_min_mm=hu_cfg.smooth_min_mm,
        smooth_max_mm=hu_cfg.smooth_max_mm,
        smooth_max_vox=hu_cfg.smooth_max_vox,
        muscle_offset_hu=hu_cfg.muscle_offset_hu,
        hu_min_clamp=hu_cfg.hu_min_clamp,
        hu_max_clamp=hu_cfg.hu_max_clamp,
        min_phys_vol_mm3=hu_cfg.min_phys_vol_mm3,
        min_voxels_floor=hu_cfg.min_voxels_floor,
    )

    obs_hu_gt_audit = build_unbiased_gt_high_hu_audit_mask(
        ct_kji, body_kji, lung_kji, bones_kji, tumor_kji, spacing_xyz,
        fixed_ref_hu=hu_cfg.fixed_ref_hu,
        min_phys_vol_mm3=hu_cfg.min_phys_vol_mm3,
        min_voxels_floor=hu_cfg.min_voxels_floor,
        noise_trigger_hu=hu_cfg.noise_trigger_hu,
        gt_smooth_mm=hu_cfg.gt_audit_smooth_mm,
        smooth_max_vox=hu_cfg.smooth_max_vox,
    )

    # 2. Shared 3D Physical EDTs
    dist_bone = compute_edt_mm(bones_kji, spacing_xyz)
    dist_med = compute_edt_mm(med_kji, spacing_xyz)
    dist_abd = compute_edt_mm(abd_kji, spacing_xyz)
    dist_ves = compute_edt_mm(vessels_kji, spacing_xyz)
    dist_hu_fixed = compute_edt_mm(obs_hu_fixed, spacing_xyz)
    dist_hu_adapt = compute_edt_mm(obs_hu_adapt, spacing_xyz)
    dist_sem_all = np.minimum(np.minimum(dist_bone, dist_med), np.minimum(dist_ves, dist_abd))

    grad_k, grad_j, grad_i = _smooth_lung_gradients(lung_kji)

    # 3. Skin Entry Pool (exact match to planner_engine.py)
    skin_shell = _erode_body_shell(body_kji, spacing_xyz)
    sk_k, sk_j, sk_i = np.where(skin_shell)
    sk_ras_all = (M_ijk2ras @ np.column_stack([sk_i, sk_j, sk_k, np.ones_like(sk_i)]).T).T[:, :3]
    dists_all = np.linalg.norm(sk_ras_all - target_ras, axis=1)
    in_range = sk_ras_all[dists_all <= 145.0]
    if len(in_range) == 0:
        in_range = sk_ras_all[np.argsort(dists_all)[:min(2000, len(sk_ras_all))]]

    ax_tol = max(1.5, spacing_xyz[2] * 0.75)
    axial_pool = in_range[np.abs(in_range[:, 2] - target_ras[2]) <= ax_tol]
    step_3d = max(1, len(in_range) // max_cand_3d)
    cand_3d = in_range[::step_3d]
    if len(axial_pool) > 0:
        step_ax = max(1, len(axial_pool) // 400)
        cand_entries = np.vstack([cand_3d, axial_pool[::step_ax]])
    else:
        cand_entries = cand_3d

    # 4. Vectorized Ray Sampling
    t_vals_1d = np.linspace(0.0, 1.0, n_steps)
    rays_ras = cand_entries[:, None, :] + t_vals_1d[None, :, None] * (target_ras[None, None, :] - cand_entries[:, None, :])
    rays_ijk = np.rint(rays_ras @ M_ras2ijk[:3, :3].T + M_ras2ijk[:3, 3]).astype(np.int32)
    vi = np.clip(rays_ijk[:, :, 0], 0, X_dim - 1)
    vj = np.clip(rays_ijk[:, :, 1], 0, Y_dim - 1)
    vk = np.clip(rays_ijk[:, :, 2], 0, Z_dim - 1)

    p_bone = dist_bone[vk, vj, vi]
    p_med = dist_med[vk, vj, vi]
    p_abd = dist_abd[vk, vj, vi]
    p_ves = dist_ves[vk, vj, vi]
    p_hu_fix = dist_hu_fixed[vk, vj, vi]
    p_hu_adp = dist_hu_adapt[vk, vj, vi]
    p_sem = dist_sem_all[vk, vj, vi]
    p_lung = lung_kji[vk, vj, vi] > 0
    p_tum = tumor_kji[vk, vj, vi] > 0
    out_tum = ~p_tum

    min_bone = np.where(out_tum, p_bone, 999.0).min(axis=1)
    min_med = np.where(out_tum, p_med, 999.0).min(axis=1)
    min_abd = np.where(out_tum, p_abd, 999.0).min(axis=1)
    min_ves = np.where(out_tum, p_ves, 999.0).min(axis=1)
    min_hu_fix = np.where(out_tum, p_hu_fix, 999.0).min(axis=1)
    min_hu_adp = np.where(out_tum, p_hu_adp, 999.0).min(axis=1)
    min_sem = np.where(out_tum, p_sem, 999.0).min(axis=1)

    total_len = np.linalg.norm(target_ras[None, :] - cand_entries, axis=1)
    lung_len = total_len * p_lung.mean(axis=1)
    extrapulm_len = total_len - lung_len
    u_all = (target_ras[None, :] - cand_entries) / np.maximum(total_len[:, None], 1e-6)
    outplane_deg = np.degrees(np.arcsin(np.clip(np.abs(u_all[:, 2]), 0.0, 1.0)))

    pleura_cache: Dict[int, float] = {}

    def get_pleura_angle(idx: int) -> float:
        if idx in pleura_cache:
            return pleura_cache[idx]
        if lung_len[idx] < 1.0:
            pleura_cache[idx] = 0.0
            return 0.0
        l_steps = np.where(p_lung[idx])[0]
        if len(l_steps) == 0:
            pleura_cache[idx] = 0.0
            return 0.0
        p_ijk = np.rint(rays_ras[idx, l_steps[0]] @ M_ras2ijk[:3, :3].T + M_ras2ijk[:3, 3]).astype(np.int32)
        pi = np.clip(p_ijk[0], 0, X_dim - 1)
        pj = np.clip(p_ijk[1], 0, Y_dim - 1)
        pk = np.clip(p_ijk[2], 0, Z_dim - 1)
        n_ras = M_norm_ijk2ras @ np.array([grad_i[pk, pj, pi], grad_j[pk, pj, pi], grad_k[pk, pj, pi]])
        nn = np.linalg.norm(n_ras)
        ang = 45.0 if nn < 1e-6 else float(np.degrees(np.arccos(np.clip(np.dot(u_all[idx], n_ras / nn), -1.0, 1.0))))
        pleura_cache[idx] = ang
        return ang

    # Analytical EM risk under Adaptive HU (for A3, B4U, B5) and Fixed HU (for A2)
    em_adp = evaluate_em_chance_constraints(
        p_bone, p_med, p_abd, p_ves, p_hu_adp, out_tum, total_len, t_vals_1d,
        sigma_p_mm=em_cfg.sigma_p_mm, sigma_deg=em_cfg.sigma_deg, needle_radius_mm=em_cfg.needle_radius_mm,
    )
    em_fix = evaluate_em_chance_constraints(
        p_bone, p_med, p_abd, p_ves, p_hu_fix, out_tum, total_len, t_vals_1d,
        sigma_p_mm=em_cfg.sigma_p_mm, sigma_deg=em_cfg.sigma_deg, needle_radius_mm=em_cfg.needle_radius_mm,
    )

    # ---------------- [1] B4_StaticDual_v32 (Baseline) ----------------
    idx_b4, tier_b4 = _run_b4_static_tiered(
        min_med, min_abd, min_ves, min_bone, min_hu_fix, min_sem,
        total_len, extrapulm_len, lung_len, outplane_deg, get_pleura_angle
    )

    # ---------------- [2] A1_AdaptHU_Only (+Module 1 ONLY) ----------------
    idx_a1, tier_a1 = _run_b4_static_tiered(
        min_med, min_abd, min_ves, min_bone, min_hu_adp, min_sem,
        total_len, extrapulm_len, lung_len, outplane_deg, get_pleura_angle
    )

    # ---------------- [3] A2_DepthEM_Only (+Module 2 ONLY, Fixed HU, Scalar sum) ----------------
    a2_feas, a2_pl, tier_a2 = _select_depth_em_feasible(
        p_bone, p_med, p_abd, p_ves, p_hu_fix, out_tum,
        total_len, extrapulm_len, t_vals_1d, em_cfg, get_pleura_angle
    )
    if len(a2_feas) > 0:
        min_vit_a2 = np.minimum(min_med[a2_feas], min_abd[a2_feas])
        f_risk_a2 = (
            0.45 * np.exp(-min_vit_a2 / 6.0) +
            0.30 * np.exp(-min_ves[a2_feas] / 4.0) +
            0.25 * np.exp(-np.minimum(min_bone[a2_feas], min_hu_fix[a2_feas]) / 4.0)
        )
        sc_a2 = (
            0.35 * norm01(f_risk_a2) +
            0.25 * norm01(total_len[a2_feas]) +
            0.20 * norm01(lung_len[a2_feas]) +
            0.10 * norm01(a2_pl) +
            0.10 * norm01(outplane_deg[a2_feas])
        )
        idx_a2 = int(a2_feas[np.argmin(sc_a2)])
    else:
        idx_a2 = int(np.argmax(np.minimum(em_fix["z_vital"], em_fix["z_std"])))

    # ---------------- [4] A3_NoPareto_Scalar (+Modules 1+2, Linear Scalar on F) ----------------
    # ---------------- [6] B5_EM_UAP_v42 (+Modules 1+2+3, Exact Pareto + TOPSIS) ----------------
    b5_feas, b5_pl, tier_b5 = _select_depth_em_feasible(
        p_bone, p_med, p_abd, p_ves, p_hu_adp, out_tum,
        total_len, extrapulm_len, t_vals_1d, em_cfg, get_pleura_angle
    )
    tier_a3 = tier_b5
    sensitivity_idx: Dict[str, int] = {}

    if len(b5_feas) > 0:
        f1_b5 = em_adp["risk_em_weighted"][b5_feas]
        f2_b5 = lung_len[b5_feas] + pareto_cfg.pleura_weight_mm_per_deg * b5_pl
        f3_b5 = total_len[b5_feas] + pareto_cfg.outplane_weight_mm_per_deg * outplane_deg[b5_feas]

        # A3: Traditional linear scalarization directly on entire feasible pool F (no Pareto filtering)
        sc_a3 = 0.45 * norm01(f1_b5) + 0.30 * norm01(f2_b5) + 0.25 * norm01(f3_b5)
        idx_a3 = int(b5_feas[np.argmin(sc_a3)])

        # B5 + All 5 TOPSIS Weight Sensitivity Profiles on exact Pareto Front P*
        for wname, wvec in WEIGHT_PROFILES.items():
            pres = select_pareto_knee(b5_feas, f1_b5, f2_b5, f3_b5, knee_weights=wvec)
            sensitivity_idx[wname] = int(pres["knee_idx"])
            if wname == "W0_Balanced":
                idx_b5 = int(pres["knee_idx"])
                pareto_size_b5 = int(pres["pareto_size"])
    else:
        idx_fb = int(np.argmax(np.minimum(em_adp["z_vital"], em_adp["z_std"])))
        idx_a3 = idx_fb
        idx_b5 = idx_fb
        pareto_size_b5 = 1
        for wname in WEIGHT_PROFILES:
            sensitivity_idx[wname] = idx_fb

    # ---------------- [5] B4U_UniformMargin (External Uniform Conservative Margin Rebuttal) ----------------
    u_feas = np.array([], dtype=np.int32)
    u_pl = np.array([], dtype=np.float64)
    tier_u = "Fallback"
    for ut in UNIFORM_CONSERVATIVE_TIERS:
        umask = (
            (total_len <= ut["max_tot_mm"]) & (extrapulm_len <= ut["max_extra_mm"]) &
            (min_med >= ut["vital_mm"]) & (min_abd >= ut["vital_mm"]) &
            (min_bone >= ut["std_mm"]) & (min_ves >= ut["std_mm"]) & (min_hu_adp >= ut["std_mm"])
        )
        if np.any(umask):
            pre = np.where(umask)[0]
            pl = np.array([get_pleura_angle(int(i)) for i in pre])
            keep = pl <= ut["max_pleura_deg"]
            if np.any(keep):
                u_feas, u_pl, tier_u = pre[keep], pl[keep], ut["name"]
            else:
                u_feas, u_pl, tier_u = pre, pl, ut["name"] + "_PlRelax"
            break

    if len(u_feas) > 0:
        f1_u = em_adp["risk_em_weighted"][u_feas]
        f2_u = lung_len[u_feas] + pareto_cfg.pleura_weight_mm_per_deg * u_pl
        f3_u = total_len[u_feas] + pareto_cfg.outplane_weight_mm_per_deg * outplane_deg[u_feas]
        pres_u = select_pareto_knee(u_feas, f1_u, f2_u, f3_u, knee_weights=pareto_cfg.knee_weights)
        idx_u = int(pres_u["knee_idx"])
        pareto_size_u = int(pres_u["pareto_size"])
    else:
        idx_u = int(np.argmax(np.minimum(min_sem, min_hu_adp)))
        pareto_size_u = 1

    plan_time_s = time.time() - t_start

    def _pack_record(midx: int, tier_str: str, pf_sz: int, use_adp_em: bool = True):
        em_src = em_adp if use_adp_em else em_fix
        return {
            "idx": midx,
            "entry_ras": cand_entries[midx].copy(),
            "target_ras": target_ras.copy(),
            "Tier": tier_str,
            "Tier1_Strict": int(tier_str == "Tier1_Strict"),
            "ParetoSize": pf_sz,
            "Total_mm": float(total_len[midx]),
            "Lung_mm": float(lung_len[midx]),
            "Extrapulm_mm": float(extrapulm_len[midx]),
            "MinBone_mm": float(min_bone[midx]),
            "MinMed_mm": float(min_med[midx]),
            "MinVes_mm": float(min_ves[midx]),
            "MinHU_Adp_mm": float(min_hu_adp[midx]),
            "OutPlane_deg": float(outplane_deg[midx]),
            "Pleura_deg": float(get_pleura_angle(midx)),
            "EM_Z_Vital": float(em_src["z_vital"][midx]),
            "EM_Z_Std": float(em_src["z_std"][midx]),
            "EM_PredColl_pct": float(em_src["p_union"][midx] * 100.0),
            "PlanTime_s": float(plan_time_s),
        }

    ablation_records = {
        "B4_StaticDual_v32":  _pack_record(idx_b4, tier_b4, 0, use_adp_em=False),
        "A1_AdaptHU_Only":    _pack_record(idx_a1, tier_a1, 0, use_adp_em=True),
        "A2_DepthEM_Only":    _pack_record(idx_a2, tier_a2, 0, use_adp_em=False),
        "A3_NoPareto_Scalar": _pack_record(idx_a3, tier_a3, 0, use_adp_em=True),
        "B4U_UniformMargin":  _pack_record(idx_u,  tier_u,  pareto_size_u, use_adp_em=True),
        "B5_EM_UAP_v42":      _pack_record(idx_b5, tier_b5, pareto_size_b5, use_adp_em=True),
    }

    sensitivity_records = {
        wname: _pack_record(widx, tier_b5, pareto_size_b5, use_adp_em=True)
        for wname, widx in sensitivity_idx.items()
    }

    return {
        "target_ras": target_ras,
        "tumor_vol_cm3": tumor_vol_cm3,
        "hu_diag": hu_diag,
        "ablation": ablation_records,
        "sensitivity": sensitivity_records,
        "obs_hu_gt_audit": obs_hu_gt_audit,
        "plan_time_s": plan_time_s,
    }
