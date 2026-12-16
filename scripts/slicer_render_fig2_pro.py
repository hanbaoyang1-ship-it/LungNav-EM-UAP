"""
Fig 2 Publication-Grade Showcase Renderer for 3D Slicer (LungNav v4.2 Pro).
Upgrades over v1:
  1) Dynamic local FOV zoom on along-needle MPR views (eliminates 60-70% black borders).
  2) Disables Slicer corner text watermarks ("B: lung_033") for clean journal figures.
  3) High-contrast non-colliding palette:
       - Tumor: Bright Yellow (1.00, 0.88, 0.10)
       - B5 EM-UAP v4.2: Vivid Emerald Green (0.10, 0.86, 0.45), thick 1.75 mm tube + entry sphere
       - B4 Static-Dual: Bright Amber Orange (0.96, 0.55, 0.05), 1.45 mm tube + entry sphere
       - B3 Lit-Semantic: Vivid Magenta (0.88, 0.18, 0.62), 1.35 mm tube + entry sphere
       - Pulmonary Vessels: Cobalt Blue (0.20, 0.48, 0.92)
       - Bones: Semi-transparent Ivory (opacity 0.52) so needles behind ribs are clearly visible
  4) Closer 3D anatomical camera framing (185 mm focal distance).

Local Folder Placement:
  Run from repository root or edit local paths below:

Launch inside 3D Slicer Python Console (Ctrl + 3):
  exec(open(r"/path/to/LungNav-EM-UAP/scripts/slicer_render_fig2_pro.py", encoding="utf-8").read())
"""
import os
import csv
import numpy as np
import vtk
import slicer

# ==================== USER PATH CONFIG (EDIT TO MATCH YOUR LOCAL DATA PATHS) ====================
BASE_DIR     = r"./slicer_outputs"
TRAJ_CSV     = r"./results/msd63_benchmark/trajectories_v42_MSD_63.csv"
CT_ROOT      = r"./data/Task06_Lung/imagesTr"
LABEL_ROOT   = r"./data/Task06_Lung/labelsTr"
MASK_ROOT    = r"./data/seg_masks"
OUT_IMG_ROOT = os.path.join(BASE_DIR, "rendered_raw_pro")

# Top 3 showcase cases for the 3x3 Fig 2 grid (can add "lung_078", "lung_069" if desired)
SHOWCASE_CASES = ["lung_033", "lung_041", "lung_092"]
# =======================================================================================

os.makedirs(OUT_IMG_ROOT, exist_ok=True)

METHOD_STYLE = {
    "B3_LitSemantic":    {"rgb": (0.88, 0.18, 0.62), "rad3d": 1.35, "sphere": 1.8},  # Magenta
    "B4_StaticDual_v32": {"rgb": (0.96, 0.55, 0.05), "rad3d": 1.45, "sphere": 1.9},  # Amber Orange
    "B5_EM_UAP_v42":     {"rgb": (0.10, 0.86, 0.45), "rad3d": 1.75, "sphere": 2.3},  # Vivid Emerald
}

by_case = {}
with open(TRAJ_CSV, "r", encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        by_case.setdefault(r["Case"], {})[r["Method"]] = r


def _hide_corner_annotations(lm):
    """Remove Slicer default corner text overlays ('B: lung_033', etc.) from all views."""
    for vname in ["Red", "Yellow", "Green"]:
        w = lm.sliceWidget(vname)
        if w:
            ca = w.sliceView().cornerAnnotation()
            for idx in range(4):
                ca.SetText(idx, "")
            ca.VisibilityOff()
    v3w = lm.threeDWidget(0)
    if v3w:
        ca3 = v3w.threeDView().cornerAnnotation()
        for idx in range(4):
            ca3.SetText(idx, "")
        ca3.VisibilityOff()


def _load_seg(nii_path, name, rgb, op3d=0.85, vis3d=True, fill2d=False, op2d_fill=0.45):
    if not os.path.exists(nii_path):
        return None
    lbl = slicer.util.loadLabelVolume(nii_path)
    seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", name)
    slicer.modules.segmentations.logic().ImportLabelmapToSegmentationNode(lbl, seg)
    slicer.mrmlScene.RemoveNode(lbl)
    if seg.GetSegmentation().GetNumberOfSegments() == 0:
        slicer.mrmlScene.RemoveNode(seg)
        return None
    sid = seg.GetSegmentation().GetNthSegmentID(0)
    seg.GetSegmentation().GetSegment(sid).SetColor(*rgb)
    seg.CreateClosedSurfaceRepresentation()
    d = seg.GetDisplayNode()
    d.SetVisibility3D(vis3d)
    d.SetOpacity3D(op3d)
    d.SetVisibility2D(True)
    d.SetVisibility2DOutline(True)
    d.SetSliceIntersectionThickness(2)
    d.SetVisibility2DFill(fill2d)
    if fill2d:
        d.SetOpacity2DFill(op2d_fill)
    return seg


def _add_needle_with_hub(name, pe, pt, rgb, rad3d=1.5, sphere_r=2.0):
    """Create 3D/2D needle shaft tube + skin entry hub sphere for unmistakable 3D visibility."""
    ls = vtk.vtkLineSource()
    ls.SetPoint1(*pe)
    ls.SetPoint2(*pt)
    tf = vtk.vtkTubeFilter()
    tf.SetInputConnection(ls.GetOutputPort())
    tf.SetRadius(rad3d)
    tf.SetNumberOfSides(24)
    tf.CappingOn()
    tf.Update()

    sp = vtk.vtkSphereSource()
    sp.SetCenter(*pe)
    sp.SetRadius(sphere_r)
    sp.SetThetaResolution(20)
    sp.SetPhiResolution(20)
    sp.Update()

    app = vtk.vtkAppendPolyData()
    app.AddInputData(tf.GetOutput())
    app.AddInputData(sp.GetOutput())
    app.Update()

    mn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", name)
    mn.SetAndObservePolyData(app.GetOutput())
    mn.CreateDefaultDisplayNodes()
    md = mn.GetDisplayNode()
    md.SetColor(*rgb)
    md.SetAmbient(0.25)
    md.SetDiffuse(0.80)
    md.SetSpecular(0.30)
    md.SetVisibility2D(True)
    md.SetSliceIntersectionThickness(3)
    return mn


def _align_and_zoom_slice(lm, vname, normal, trans, origin, fov_mm=160.0):
    """Align slice along needle trajectory and zoom to local anatomical neighborhood."""
    w = lm.sliceWidget(vname)
    sn = w.mrmlSliceNode()
    sn.SetSliceOffset(0.0)
    sn.SetSliceToRASByNTP(
        float(normal[0]), float(normal[1]), float(normal[2]),
        float(trans[0]), float(trans[1]), float(trans[2]),
        float(origin[0]), float(origin[1]), float(origin[2]), 0
    )
    sn.UpdateMatrices()

    # Preserve slice aspect ratio while locking physical FOV to local region around needle
    cur_fov = sn.GetFieldOfView()
    aspect = float(cur_fov[0]) / max(float(cur_fov[1]), 1e-6)
    if aspect >= 1.0:
        fov_y = float(fov_mm)
        fov_x = float(fov_mm) * aspect
    else:
        fov_x = float(fov_mm)
        fov_y = float(fov_mm) / max(aspect, 0.25)
    sn.SetFieldOfView(fov_x, fov_y, float(cur_fov[2]))
    sn.UpdateMatrices()
    sn.JumpSliceByCentering(float(origin[0]), float(origin[1]), float(origin[2]))


for cid in SHOWCASE_CASES:
    if cid not in by_case:
        print(f"[SKIP] {cid} not in {TRAJ_CSV}")
        continue
    ct_path = os.path.join(CT_ROOT, f"{cid}.nii.gz")
    lbl_path = os.path.join(LABEL_ROOT, f"{cid}.nii.gz")
    mdir = os.path.join(MASK_ROOT, cid, "merged_for_planning")
    if not os.path.exists(mdir):
        mdir = os.path.join(MASK_ROOT, cid)
    if not (os.path.exists(ct_path) and os.path.exists(os.path.join(mdir, "obs_bones.nii.gz"))):
        print(f"[SKIP] {cid} missing local CT or masks")
        continue

    case_out = os.path.join(OUT_IMG_ROOT, cid)
    os.makedirs(case_out, exist_ok=True)
    slicer.mrmlScene.Clear(0)

    ct_node = slicer.util.loadVolume(ct_path)
    ct_disp = ct_node.GetDisplayNode()
    ct_disp.AutoWindowLevelOff()
    # Lung-mediastinum hybrid window: clearly shows lung parenchyma, vessels, and ribs simultaneously
    ct_disp.SetWindow(1450.0)
    ct_disp.SetLevel(-380.0)

    # Semi-transparent bones (0.52) so trajectories passing between/behind ribs are unobstructed!
    _load_seg(os.path.join(mdir, "obs_bones.nii.gz"),        "Bones",       (0.88, 0.84, 0.75), op3d=0.52)
    _load_seg(os.path.join(mdir, "obs_mediastinum.nii.gz"),  "Mediastinum", (0.82, 0.16, 0.18), op3d=0.78)
    _load_seg(os.path.join(mdir, "obs_lung_vessels.nii.gz"), "Vessels",     (0.20, 0.48, 0.92), op3d=0.65)
    _load_seg(os.path.join(mdir, "body_trunc.nii.gz"),       "Body",        (0.75, 0.80, 0.88), op3d=0.08)
    # Bright Yellow tumor (zero color conflict with green B5 needle!)
    _load_seg(lbl_path,                                      "Tumor",       (1.00, 0.88, 0.10), op3d=1.00, vis3d=True, fill2d=True, op2d_fill=0.50)

    lm = slicer.app.layoutManager()
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    _hide_corner_annotations(lm)

    v3n = lm.threeDWidget(0).mrmlViewNode()
    v3n.SetBoxVisible(False)
    v3n.SetAxisLabelsVisible(False)
    v3n.SetBackgroundColor(0.98, 0.98, 0.99)
    v3n.SetBackgroundColor2(0.91, 0.93, 0.96)

    # 1) Render 3D multi-method overlay (Magenta B3, Orange B4, Emerald B5)
    nodes = {}
    for mkey, st in METHOD_STYLE.items():
        rec = by_case[cid][mkey]
        pe = np.array([float(rec["Entry_R"]), float(rec["Entry_A"]), float(rec["Entry_S"])])
        pt = np.array([float(rec["Target_R"]), float(rec["Target_A"]), float(rec["Target_S"])])
        nodes[mkey] = _add_needle_with_hub(
            f"Needle_{mkey}", pe, pt, st["rgb"], rad3d=st["rad3d"], sphere_r=st["sphere"]
        )

    rec5 = by_case[cid]["B5_EM_UAP_v42"]
    pe5 = np.array([float(rec5["Entry_R"]), float(rec5["Entry_A"]), float(rec5["Entry_S"])])
    pt5 = np.array([float(rec5["Target_R"]), float(rec5["Target_A"]), float(rec5["Target_S"])])
    u5 = (pt5 - pe5) / np.linalg.norm(pt5 - pe5)
    pmid5 = 0.5 * (pe5 + pt5)
    out_v = -u5
    side_v = np.cross(np.array([0.0, 0.0, 1.0]), out_v)
    side_v = side_v / np.linalg.norm(side_v) if np.linalg.norm(side_v) > 1e-6 else np.array([1.0, 0.0, 0.0])

    # Closer 3D camera (185 mm) centered on needle corridor
    v3 = lm.threeDWidget(0).threeDView()
    ren = v3.renderWindow().GetRenderers().GetFirstRenderer()
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*(pmid5 + 8.0 * u5))
    cam.SetPosition(*(pmid5 + 185.0 * out_v + 135.0 * side_v + np.array([0.0, 0.0, 38.0])))
    cam.SetViewUp(0.0, 0.0, 1.0)
    ren.ResetCameraClippingRange()
    slicer.util.forceRenderAllViews()
    slicer.app.processEvents()
    v3.grab().save(os.path.join(case_out, f"{cid}_3D_Overlay.png"))

    # 2) Render zoomed along-needle MPR1 & MPR2 for B4 vs. B5
    for mkey in ["B4_StaticDual_v32", "B5_EM_UAP_v42"]:
        for k, n in nodes.items():
            n.GetDisplayNode().SetVisibility2D(k == mkey)
        rec = by_case[cid][mkey]
        pe = np.array([float(rec["Entry_R"]), float(rec["Entry_A"]), float(rec["Entry_S"])])
        pt = np.array([float(rec["Target_R"]), float(rec["Target_A"]), float(rec["Target_S"])])
        L_mm = float(np.linalg.norm(pt - pe))
        u = (pt - pe) / max(L_mm, 1e-6)
        pmid = 0.5 * (pe + pt)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        v1 = np.cross(u, ref); v1 /= np.linalg.norm(v1)
        v2 = np.cross(u, v1); v2 /= np.linalg.norm(v2)

        # Dynamic local FOV (145-185 mm) zooms into the rib/vessel corridor around the needle!
        local_fov = float(np.clip(L_mm * 1.85 + 55.0, 145.0, 185.0))
        _align_and_zoom_slice(lm, "Red", v1, u, pmid, fov_mm=local_fov)
        _align_and_zoom_slice(lm, "Yellow", v2, u, pmid, fov_mm=local_fov)
        slicer.util.forceRenderAllViews()
        slicer.app.processEvents()
        lm.sliceWidget("Red").sliceView().grab().save(os.path.join(case_out, f"{cid}_{mkey}_MPR1.png"))
        lm.sliceWidget("Yellow").sliceView().grab().save(os.path.join(case_out, f"{cid}_{mkey}_MPR2.png"))

    print(f"[OK] Rendered zoomed Pro views for {cid} -> {case_out}")

print("=== All Fig 2 Pro Slicer Views Completed ===")
