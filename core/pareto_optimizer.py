"""
Innovation 3: Exact Multi-Objective Pareto Front Extraction & TOPSIS/Utopia
Knee-Point Selection for Clinician-Interpretable Trajectory Decision Support.
"""
from typing import Dict, Tuple
import numpy as np


def extract_pareto_front(objectives: np.ndarray) -> np.ndarray:
    """
    Return exact boolean mask of non-dominated points (minimization) for shape (N, M).
    Uses lexicographic sorting across all objectives so no later point can dominate
    an earlier point even when ties exist.
    """
    n = objectives.shape[0]
    if n == 0:
        return np.zeros(0, dtype=bool)
    if n == 1:
        return np.ones(1, dtype=bool)

    order = np.lexsort(objectives[:, ::-1].T)
    sorted_obj = objectives[order]
    is_nd = np.ones(n, dtype=bool)

    for i in range(n):
        if not is_nd[i]:
            continue
        rem = is_nd[i + 1:]
        if not np.any(rem):
            break
        sub = sorted_obj[i + 1:][rem]
        dom = np.all(sub >= sorted_obj[i], axis=1) & np.any(sub > sorted_obj[i], axis=1)
        if np.any(dom):
            rem_idx = np.where(rem)[0]
            is_nd[i + 1 + rem_idx[dom]] = False

    mask = np.zeros(n, dtype=bool)
    mask[order] = is_nd
    return mask


def select_pareto_knee(
    feas_indices: np.ndarray,
    f1_risk: np.ndarray,
    f2_trauma: np.ndarray,
    f3_access: np.ndarray,
    knee_weights: Tuple[float, float, float] = (0.45, 0.30, 0.25),
) -> Dict[str, object]:
    """
    Compute exact Pareto front on feasible candidates and select:
    - knee_idx: Balanced Knee-Point via weighted TOPSIS closeness
    - safety_idx: Safest point on Pareto front (min f1)
    - trauma_idx: Minimum intrapulmonary trauma point on Pareto front (min f2)
    """
    # Quantize sub-0.01% analytical risk (>4.3 sigma) to 0.0 to prevent floating-point
    # degenerate Pareto tails on wide-corridor cases
    f1_eff = np.where(f1_risk < 1e-4, 0.0, f1_risk)
    objs = np.column_stack([f1_eff, f2_trauma, f3_access]).astype(np.float64)
    nd_mask = extract_pareto_front(objs)
    pf_local = np.where(nd_mask)[0]
    pf_objs = objs[pf_local]

    mins = pf_objs.min(axis=0)
    maxs = pf_objs.max(axis=0)
    spans = np.where((maxs - mins) > 1e-9, maxs - mins, 1.0)
    pf_norm = (pf_objs - mins) / spans

    w = np.array(knee_weights, dtype=np.float64)
    w = w / w.sum()

    d_utopia = np.sqrt(np.sum(w[None, :] * (pf_norm ** 2), axis=1))
    d_nadir = np.sqrt(np.sum(w[None, :] * ((1.0 - pf_norm) ** 2), axis=1))
    closeness = d_nadir / np.maximum(d_utopia + d_nadir, 1e-12)

    best_pf_pos = int(np.argmax(closeness))
    knee_global_idx = int(feas_indices[pf_local[best_pf_pos]])
    safety_global_idx = int(feas_indices[pf_local[int(np.argmin(pf_objs[:, 0]))]])
    trauma_global_idx = int(feas_indices[pf_local[int(np.argmin(pf_objs[:, 1]))]])

    return {
        "knee_idx": knee_global_idx,
        "safety_idx": safety_global_idx,
        "trauma_idx": trauma_global_idx,
        "pareto_size": int(len(pf_local)),
        "pareto_global_indices": feas_indices[pf_local],
        "pareto_objs": pf_objs,
        "knee_pf_pos": best_pf_pos,
    }
