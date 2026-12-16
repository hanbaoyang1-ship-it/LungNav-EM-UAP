"""
Unified 5-Method Planning Engine for LungNav v4.2 (CAS Tier 2-3 Benchmark):
  - B1_Shortest:       Euclidean shortest geometric baseline
  - B2_AxialOnly:      Single-slice axial CT-guided baseline
  - B3_LitSemantic:    Literature-style semantic-only hard-constraint weighted planner
                       (Baegert/Seitel paradigm)
  - B4_StaticDual_v32: Prior v3.2 static dual-constraint method (unsmoothed HU>180,
                       fixed 10-voxel CC, static margins, scalar weights)
  - B5_EM_UAP_v42:     PROPOSED v4.2 method:
                       (1) Laplacian-triggered 3D noise-adaptive pre-filtering +
                           unbiased muscle-anchored HU + physical-volume (8 mm^3) 3D-CC
                       (2) Depth-adaptive Rayleigh 6-DoF EM chance constraints
                       (3) 3-objective exact Pareto front & TOPSIS Knee-Point selection
"""
import time
from typing import Dict, Tuple, Any
import numpy as np

try:
    import SimpleITK as sitk
    HAS_SITK = True
except ImportError:
    HAS_SITK = False
    from scipy import ndimage as ndi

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


def norm01(arr: np.ndarray) -> np.ndarray:
    r = float(arr.max() - arr.min())
    return (arr - arr.min()) / r if r > 1e-8 else np.zeros_like(arr)


def extract_target_ras(
    tumor_kji: np.ndarray,
    M_ijk2ras: np.ndarray,
    spacing_xyz: Tuple[float, float, float],
) -> Tuple[np.ndarray, float]:
    """Extract target point inside the largest tumor connected component closest to its centroid."""
    if HAS_SITK:
        cc = sitk.ConnectedComponent(sitk.GetImageFromArray(tumor_kji.astype(np.uint8)))
        relab = sitk.RelabelComponent(cc, sortByObjectSize=True)
        main_tum = (sitk.GetArrayFromImage(relab) == 1)
    else:
        lbl, n = ndi.label(tumor_kji > 0)
        if n == 0:
            raise ValueError("Empty tumor mask")
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        main_tum = (lbl == int(np.argmax(sizes)))

    k_idx, j_idx, i_idx = np.where(main_tum)
    if len(k_idx) == 0:
        raise ValueError("Empty tumor mask")
    ijk_hom = np.column_stack([i_idx, j_idx, k_idx, np.ones_like(i_idx)])
    ras_pts = (M_ijk2ras @ ijk_hom.T).T[:, :3]
    centroid = ras_pts.mean(axis=0)
    best_i = int(np.argmin(np.linalg.norm(ras_pts - centroid, axis=1)))
    vol_cm3 = (int(tumor_kji.sum()) * spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2]) / 1000.0
    return ras_pts[best_i], float(vol_cm3)


def _erode_body_shell(body_kji: np.ndarray, spacing_xyz: Tuple[float, float, float]) -> np.ndarray:
    if HAS_SITK:
        eroded = sitk.GetArrayFromImage(
            sitk.BinaryErode(sitk.GetImageFromArray(body_kji.astype(np.uint8)), (1, 1, 1))
        )
    else:
        eroded = ndi.binary_erosion(body_kji > 0, structure=np.ones((3, 3, 3), dtype=bool)).astype(np.uint8)
    shell = (body_kji > 0) & (eroded == 0)
    z_margin = max(2, int(round(6.0 / max(spacing_xyz[2], 0.5))))
    if shell.shape[0] > 2 * z_margin:
        shell[:z_margin, :, :] = False
        shell[-z_margin:, :, :] = False
    return shell


def _smooth_lung_gradients(lung_kji: np.ndarray):
    if HAS_SITK:
        sm = sitk.GetArrayFromImage(
            sitk.SmoothingRecursiveGaussian(sitk.GetImageFromArray(lung_kji.astype(np.float32)), 2.0)
        )
    else:
        sm = ndi.gaussian_filter(lung_kji.astype(np.float32), sigma=2.0)
    return np.gradient(sm)


def plan_all_five_methods(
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
    Run all 5 planning methods on a single CT volume with shared geometric preprocessing.
    """
    em_cfg = em_cfg or EMUncertaintyConfig()
    hu_cfg = hu_cfg or AdaptiveHUConfig()
    pareto_cfg = pareto_cfg or ParetoConfig()

    t_start = time.time()
    Z_dim, Y_dim, X_dim = ct_kji.shape
    M_ras2ijk = np.linalg.inv(M_ijk2ras)
    M_norm_ijk2ras = M_ras2ijk[:3, :3].T

    target_ras, tumor_vol_cm3 = extract_target_ras(tumor_kji, M_ijk2ras, spacing_xyz)

    # 1a. Fixed v3.2 high-HU mask (unsmoothed >180 HU, >=10 voxels) for B4 ablation
    obs_hu_fixed_raw = ((ct_kji > hu_cfg.fixed_ref_hu) & (body_kji > 0) & (tumor_kji == 0)).astype(np.uint8)
    obs_hu_fixed = cc_filter_by_voxels(obs_hu_fixed_raw, min_voxels=hu_cfg.fixed_ref_voxels)
    del obs_hu_fixed_raw

    # 1b. v4.2 Physics-decoupled adaptive high-HU mask for B5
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
    hu_diag["b4_fixed_hu_voxels"] = int(obs_hu_fixed.sum())

    # 1c. Method-agnostic physical GT audit mask (fixed 180 HU, 8 mm^3, mild noise-triggered filter)
    obs_hu_gt_audit = build_unbiased_gt_high_hu_audit_mask(
        ct_kji, body_kji, lung_kji, bones_kji, tumor_kji, spacing_xyz,
        fixed_ref_hu=hu_cfg.fixed_ref_hu,
        min_phys_vol_mm3=hu_cfg.min_phys_vol_mm3,
        min_voxels_floor=hu_cfg.min_voxels_floor,
        noise_trigger_hu=hu_cfg.noise_trigger_hu,
        gt_smooth_mm=hu_cfg.gt_audit_smooth_mm,
        smooth_max_vox=hu_cfg.smooth_max_vox,
    )

    # 2. 3D Euclidean Distance Fields (physical mm)
    dist_bone = compute_edt_mm(bones_kji, spacing_xyz)
    dist_med = compute_edt_mm(med_kji, spacing_xyz)
    dist_abd = compute_edt_mm(abd_kji, spacing_xyz)
    dist_ves = compute_edt_mm(vessels_kji, spacing_xyz)
    dist_hu_fixed = compute_edt_mm(obs_hu_fixed, spacing_xyz)
    dist_hu_adapt = compute_edt_mm(obs_hu_adapt, spacing_xyz)
    dist_sem_all = np.minimum(np.minimum(dist_bone, dist_med), np.minimum(dist_ves, dist_abd))

    grad_k, grad_j, grad_i = _smooth_lung_gradients(lung_kji)

    # 3. Chest wall candidate entry sampling (3D + axial enrichment)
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

    # 4. Vectorized ray sampling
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

    # Analytical EM risk for ALL candidates
    em_stats = evaluate_em_chance_constraints(
        p_bone, p_med, p_abd, p_ves, p_hu_adp, out_tum,
        total_len, t_vals_1d,
        sigma_p_mm=em_cfg.sigma_p_mm,
        sigma_deg=em_cfg.sigma_deg,
        needle_radius_mm=em_cfg.needle_radius_mm,
    )

    # ---------------- B1: Shortest Euclidean Baseline ----------------
    idx_b1 = int(np.argmin(total_len))

    # ---------------- B2: Single-Slice Axial Baseline ----------------
    ax_mask = (np.abs(cand_entries[:, 2] - target_ras[2]) <= ax_tol) & (total_len <= 140.0)
    ax_safe = ax_mask & (min_sem >= 2.0)
    if np.any(ax_safe):
        ax_cands = np.where(ax_safe)[0]
        idx_b2 = int(ax_cands[np.argmin(total_len[ax_cands])])
    elif np.any(ax_mask):
        ax_cands = np.where(ax_mask)[0]
        idx_b2 = int(ax_cands[np.argmax(min_sem[ax_cands])])
    else:
        idx_b2 = idx_b1

    # ---------------- B3: Literature Semantic-Only Baseline (Baegert/Seitel paradigm) ----------------
    b3_mask = (total_len <= 130.0) & (extrapulm_len <= 75.0) & (min_sem >= 2.5)
    if not np.any(b3_mask):
        b3_mask = (total_len <= 145.0) & (min_sem >= 1.5)
    if not np.any(b3_mask):
        b3_mask = (total_len <= 145.0) & (min_sem >= 0.5)
    if np.any(b3_mask):
        b3_pre = np.where(b3_mask)[0]
        b3_pl = np.array([get_pleura_angle(int(i)) for i in b3_pre])
        keep = b3_pl <= 65.0
        if not np.any(keep):
            keep = np.ones(len(b3_pre), dtype=bool)
        b3_f = b3_pre[keep]
        b3_pl_f = b3_pl[keep]
        clear_pen = 1.0 / np.maximum(min_sem[b3_f], 0.5)
        b3_score = (
            0.35 * norm01(clear_pen) +
            0.35 * norm01(total_len[b3_f]) +
            0.20 * norm01(lung_len[b3_f]) +
            0.10 * norm01(b3_pl_f)
        )
        idx_b3 = int(b3_f[np.argmin(b3_score)])
    else:
        idx_b3 = int(np.argmax(min_sem))

    # ---------------- B4: Static Dual-Constraint v3.2 (Internal Ablation) ----------------
    def b4_filter(mt, vt, bt, ht, em, tm):
        return (
            (total_len <= tm) & (extrapulm_len <= em) &
            (min_med >= mt) & (min_abd >= mt) &
            (min_ves >= vt) & (min_bone >= bt) & (min_hu_fix >= ht)
        )

    b4_mask = b4_filter(5.0, 2.0, 2.0, 2.0, 65.0, 120.0)
    if not np.any(b4_mask):
        b4_mask = b4_filter(4.0, 1.5, 1.5, 1.5, 80.0, 135.0)
    if not np.any(b4_mask):
        b4_mask = b4_filter(2.5, 1.0, 1.0, 1.0, 95.0, 145.0)

    if np.any(b4_mask):
        b4_pre = np.where(b4_mask)[0]
        b4_pl = np.array([get_pleura_angle(int(i)) for i in b4_pre])
        keep = b4_pl <= 65.0
        if not np.any(keep):
            keep = b4_pl <= 75.0
        if not np.any(keep):
            keep = np.ones(len(b4_pre), dtype=bool)
        b4_f = b4_pre[keep]
        b4_pl_f = b4_pl[keep]
        min_vital_b4 = np.minimum(min_med[b4_f], min_abd[b4_f])
        f_risk_b4 = (
            0.45 * np.exp(-min_vital_b4 / 6.0) +
            0.30 * np.exp(-min_ves[b4_f] / 4.0) +
            0.25 * np.exp(-np.minimum(min_bone[b4_f], min_hu_fix[b4_f]) / 4.0)
        )
        b4_score = (
            0.35 * norm01(f_risk_b4) +
            0.25 * norm01(total_len[b4_f]) +
            0.20 * norm01(lung_len[b4_f]) +
            0.10 * norm01(b4_pl_f) +
            0.10 * norm01(outplane_deg[b4_f])
        )
        idx_b4 = int(b4_f[np.argmin(b4_score)])
    else:
        idx_b4 = int(np.argmax(np.minimum(min_sem, min_hu_fix)))

    # ---------------- B5: PROPOSED EM-UAP v4.2 ----------------
    b5_tier = "Fallback"
    b5_feas = np.array([], dtype=np.int32)
    b5_pleura = np.array([], dtype=np.float64)

    for tier_cfg in em_cfg.tiers:
        mask = check_depth_adaptive_tier_mask(
            p_bone, p_med, p_abd, p_ves, p_hu_adp, out_tum,
            total_len, extrapulm_len, t_vals_1d, tier_cfg,
            sigma_p_mm=em_cfg.sigma_p_mm,
            sigma_deg=em_cfg.sigma_deg,
            needle_radius_mm=em_cfg.needle_radius_mm,
        )
        if np.any(mask):
            pre = np.where(mask)[0]
            pl = np.array([get_pleura_angle(int(i)) for i in pre])
            keep = pl <= tier_cfg["max_pleura_deg"]
            if np.any(keep):
                b5_tier = tier_cfg["name"]
                b5_feas = pre[keep]
                b5_pleura = pl[keep]
                break
            else:
                b5_tier = tier_cfg["name"] + "_PlRelax"
                b5_feas = pre
                b5_pleura = pl
                break

    if len(b5_feas) > 0:
        f1_risk = em_stats["risk_em_weighted"][b5_feas]
        f2_trauma = lung_len[b5_feas] + pareto_cfg.pleura_weight_mm_per_deg * b5_pleura
        f3_access = total_len[b5_feas] + pareto_cfg.outplane_weight_mm_per_deg * outplane_deg[b5_feas]

        pareto_res = select_pareto_knee(
            b5_feas, f1_risk, f2_trauma, f3_access,
            knee_weights=pareto_cfg.knee_weights,
        )
        idx_b5 = int(pareto_res["knee_idx"])
    else:
        min_z_all = np.minimum(em_stats["z_vital"], em_stats["z_std"])
        idx_b5 = int(np.argmax(min_z_all))
        pareto_res = {
            "knee_idx": idx_b5,
            "safety_idx": idx_b5,
            "trauma_idx": idx_b5,
            "pareto_size": 1,
            "pareto_global_indices": np.array([idx_b5]),
            "pareto_objs": np.array([[float(em_stats["risk_em_weighted"][idx_b5]), float(lung_len[idx_b5]), float(total_len[idx_b5])]]),
            "knee_pf_pos": 0,
        }

    plan_time_s = time.time() - t_start

    methods_idx = {
        "B1_Shortest": idx_b1,
        "B2_AxialOnly": idx_b2,
        "B3_LitSemantic": idx_b3,
        "B4_StaticDual_v32": idx_b4,
        "B5_EM_UAP_v42": idx_b5,
    }

    method_records = {}
    for mkey, midx in methods_idx.items():
        method_records[mkey] = {
            "idx": midx,
            "entry_ras": cand_entries[midx].copy(),
            "target_ras": target_ras.copy(),
            "Total_mm": float(total_len[midx]),
            "Lung_mm": float(lung_len[midx]),
            "Extrapulm_mm": float(extrapulm_len[midx]),
            "MinBone_mm": float(min_bone[midx]),
            "MinMed_mm": float(min_med[midx]),
            "MinAbd_mm": float(min_abd[midx]),
            "MinVes_mm": float(min_ves[midx]),
            "MinHU_Fix_mm": float(min_hu_fix[midx]),
            "MinHU_Adp_mm": float(min_hu_adp[midx]),
            "OutPlane_deg": float(outplane_deg[midx]),
            "Pleura_deg": float(get_pleura_angle(midx)),
            "EM_Z_Vital": float(em_stats["z_vital"][midx]),
            "EM_Z_Std": float(em_stats["z_std"][midx]),
            "EM_PredColl_pct": float(em_stats["p_union"][midx] * 100.0),
            "B5_Tier": b5_tier if mkey == "B5_EM_UAP_v42" else "-",
            "ParetoSize": int(pareto_res["pareto_size"]) if mkey == "B5_EM_UAP_v42" else 0,
            "PlanTime_s": float(plan_time_s),
        }

    return {
        "target_ras": target_ras,
        "tumor_vol_cm3": tumor_vol_cm3,
        "hu_diag": hu_diag,
        "methods": method_records,
        "pareto": pareto_res,
        "obs_hu_fixed": obs_hu_fixed,
        "obs_hu_adapt": obs_hu_adapt,
        "obs_hu_gt_audit": obs_hu_gt_audit,
        "plan_time_s": plan_time_s,
    }
