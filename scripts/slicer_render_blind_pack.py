"""
3D Slicer Blinded Clinician Evaluation Slide Renderer (LungNav v4.2).
Run inside 3D Slicer Python Console:
  exec(open(r"/path/to/LungNav-EM-UAP/scripts/slicer_render_blind_pack.py", encoding="utf-8").read())
"""
import os
import json
import numpy as np
import vtk
import slicer

MANIFEST_JSON = r"./clinician_blind_pack/blind_render_manifest.json"
CT_ROOT       = r"./data/Task06_Lung/imagesTr"
LABEL_ROOT    = r"./data/Task06_Lung/labelsTr"
MASK_ROOT     = r"./data/seg_masks"
OUT_IMG_ROOT  = r"./clinician_blind_pack/rendered_slides"

os.makedirs(OUT_IMG_ROOT, exist_ok=True)
with open(MANIFEST_JSON, "r", encoding="utf-8") as f:
    manifest = json.load(f)


def _load_seg(nii_path, name, rgb, op3d=0.9, vis3d=True, fill2d=False):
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
    d.SetVisibility3D(vis3d); d.SetOpacity3D(op3d)
    d.SetVisibility2D(True); d.SetVisibility2DOutline(True); d.SetVisibility2DFill(fill2d)
    if fill2d:
        d.SetOpacity2DFill(0.42)
    return seg


def _align_slice(lm, vname, normal, trans, origin):
    w = lm.sliceWidget(vname)
    sn = w.mrmlSliceNode()
    sn.SetSliceOffset(0.0)
    sn.SetSliceToRASByNTP(
        float(normal[0]), float(normal[1]), float(normal[2]),
        float(trans[0]), float(trans[1]), float(trans[2]),
        float(origin[0]), float(origin[1]), float(origin[2]), 0
    )
    sn.UpdateMatrices()
    w.sliceLogic().FitSliceToAll()
    sn.JumpSliceByCentering(float(origin[0]), float(origin[1]), float(origin[2]))


for anon_case, info in sorted(manifest.items()):
    cid = info["real_case"]
    ct_path = os.path.join(CT_ROOT, f"{cid}.nii.gz")
    lbl_path = os.path.join(LABEL_ROOT, f"{cid}.nii.gz")
    mdir = os.path.join(MASK_ROOT, cid, "merged_for_planning")
    if not os.path.exists(mdir):
        mdir = os.path.join(MASK_ROOT, cid)
    if not (os.path.exists(ct_path) and os.path.exists(os.path.join(mdir, "obs_bones.nii.gz"))):
        print(f"[SKIP] {anon_case} ({cid}) missing local CT or masks")
        continue

    case_out = os.path.join(OUT_IMG_ROOT, anon_case)
    os.makedirs(case_out, exist_ok=True)
    slicer.mrmlScene.Clear(0)

    ct_node = slicer.util.loadVolume(ct_path)
    ct_node.SetName(anon_case)
    ct_disp = ct_node.GetDisplayNode()
    ct_disp.AutoWindowLevelOff(); ct_disp.SetWindow(1200.0); ct_disp.SetLevel(-200.0)

    _load_seg(os.path.join(mdir, "obs_bones.nii.gz"),        "Bones",       (0.86, 0.82, 0.72), 0.95)
    _load_seg(os.path.join(mdir, "obs_mediastinum.nii.gz"),  "Mediastinum", (0.85, 0.16, 0.16), 0.85)
    _load_seg(os.path.join(mdir, "obs_lung_vessels.nii.gz"), "Vessels",     (0.20, 0.45, 0.92), 0.72)
    _load_seg(os.path.join(mdir, "body_trunc.nii.gz"),       "Body",        (0.68, 0.74, 0.84), 0.14)
    _load_seg(lbl_path,                                      "Tumor",       (0.10, 0.88, 0.20), 1.00, True, True)

    lm = slicer.app.layoutManager()
    lm.setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
    v3n = lm.threeDWidget(0).mrmlViewNode()
    v3n.SetBoxVisible(False); v3n.SetAxisLabelsVisible(False)
    v3n.SetBackgroundColor(0.95, 0.96, 0.98); v3n.SetBackgroundColor2(0.86, 0.89, 0.94)

    for plbl, pdata in sorted(info["plans"].items()):
        pe = np.array(pdata["entry"], dtype=float)
        pt = np.array(pdata["target"], dtype=float)
        ls = vtk.vtkLineSource()
        ls.SetPoint1(*pe); ls.SetPoint2(*pt)
        tf = vtk.vtkTubeFilter()
        tf.SetInputConnection(ls.GetOutputPort())
        tf.SetRadius(1.1); tf.SetNumberOfSides(16); tf.CappingOn(); tf.Update()

        mn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", f"Needle_{plbl}")
        mn.SetAndObservePolyData(tf.GetOutput()); mn.CreateDefaultDisplayNodes()
        md = mn.GetDisplayNode()
        md.SetColor(1.0, 0.80, 0.0)
        md.SetVisibility2D(True); md.SetSliceIntersectionThickness(2)

        u = (pt - pe) / np.linalg.norm(pt - pe)
        pmid = 0.5 * (pe + pt)
        ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        v1 = np.cross(u, ref); v1 /= np.linalg.norm(v1)
        v2 = np.cross(u, v1); v2 /= np.linalg.norm(v2)
        _align_slice(lm, "Red", v1, u, pmid)
        _align_slice(lm, "Yellow", v2, u, pmid)

        out_v = -u
        side_v = np.cross(np.array([0.0, 0.0, 1.0]), out_v)
        side_v = side_v / np.linalg.norm(side_v) if np.linalg.norm(side_v) > 1e-6 else np.array([1.0, 0.0, 0.0])
        v3 = lm.threeDWidget(0).threeDView()
        ren = v3.renderWindow().GetRenderers().GetFirstRenderer()
        cam = ren.GetActiveCamera()
        cam.SetFocalPoint(*pmid)
        cam.SetPosition(*(pmid + 270.0 * out_v + 210.0 * side_v + np.array([0.0, 0.0, 55.0])))
        cam.SetViewUp(0.0, 0.0, 1.0)
        ren.ResetCameraClippingRange()

        slicer.util.forceRenderAllViews(); slicer.app.processEvents()
        lm.sliceWidget("Red").sliceView().grab().save(os.path.join(case_out, f"{anon_case}_{plbl}_MPR1.png"))
        lm.sliceWidget("Yellow").sliceView().grab().save(os.path.join(case_out, f"{anon_case}_{plbl}_MPR2.png"))
        v3.grab().save(os.path.join(case_out, f"{anon_case}_{plbl}_3D.png"))
        slicer.mrmlScene.RemoveNode(mn)

    print(f"[Rendered] {anon_case} (Plan_A..D) -> {case_out}")
print("=== Blinded Clinician Slides Complete ===")
