"""Component tests for the v2 alternate UI.

Pure components (geometry, selection, mapfig, filters) are tested without
streamlit; an AppTest smoke covers the full wiring. Run from drone_explorer/:

    .venv/bin/python tests/test_v2_components.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from v2 import filters, geometry, mapfig, schema, selection  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    if cond:
        print(f"  ok  {name}")
    else:
        FAILS.append(name)
        print(f" FAIL {name} {detail}")


# ---------------------------------------------------------------- geometry
print("geometry:")
(fx0, fx1), (fy0, fy1) = geometry.full_extent([0.0, 10.0], [-5.0, 5.0], 0.1)
check("full_extent pad x", abs(fx0 - -1.0) < 1e-6 and abs(fx1 - 11.0) < 1e-6, (fx0, fx1))
check("full_extent pad y", abs(fy0 - -6.0) < 1e-6 and abs(fy1 - 6.0) < 1e-6, (fy0, fy1))

zx, zy = geometry.zoom_step((0, 10), (0, 10), 0.5)
check("zoom_step centre kept", zx == (2.5, 7.5) and zy == (2.5, 7.5), (zx, zy))
zx2, zy2 = geometry.zoom_step(zx, zy, 2.0)
check("zoom_step roundtrip", zx2 == (0, 10) and zy2 == (0, 10), (zx2, zy2))

# ---------------------------------------------------------------- selection
print("selection:")
pts = [
    {"customdata": [7, "quadcopter", 3], "point_index": 1, "curve_number": 0},
    {"customdata": [42, "helicopter", 1], "point_index": 9, "curve_number": 5},
    {"customdata": None},
    {},
    {"customdata": [None]},
]
check("ids_from_points customdata order", selection.ids_from_points(pts) == [7, 42],
      selection.ids_from_points(pts))
check("ids_from_points empty", selection.ids_from_points([]) == [])

# ---------------------------------------------------------------- mapfig
print("mapfig:")
mdf = pd.DataFrame({
    "id": [0, 1, 2, 3], "x": [0.0, 1.0, 2.0, 3.0], "y": [0.0, 1.0, 0.0, 1.0],
    "cluster": [0, 0, 1, -1], "drone_type": ["a", "a", "b", "b"],
    "color": ["red", "blue", "red", "blue"],  # collides with plotly `color=`
})
fig = mapfig.build_map_figure(mdf, "color")
scatter_traces = [t for t in fig.data if t.mode is None or t.mode == "markers"]
check("mapfig one trace per category", len(fig.data) == 2, len(fig.data))
check("mapfig customdata ids", list(fig.data[0].customdata[:, 0]) +
      list(fig.data[1].customdata[:, 0]) == [0, 1, 2, 3] or
      sorted(list(fig.data[0].customdata[:, 0]) + list(fig.data[1].customdata[:, 0])) == [0, 1, 2, 3])
fig2 = mapfig.build_map_figure(mdf, "cluster", x_range=(-5, 5), y_range=(-2, 2),
                               circles=[(1, 1, 2.0, 7)])
check("mapfig x range applied", tuple(fig2.layout.xaxis.range) == (-5, 5),
      fig2.layout.xaxis.range)
check("mapfig y range applied", tuple(fig2.layout.yaxis.range) == (-2, 2))
# 3 category scatter traces ("0", "1", "-1") + 1 centroid × marker = 4
check("mapfig centroid + category traces", len(fig2.data) == 4, len(fig2.data))
# one circle shape around the centroid, bounds cx±r / cy±r
check("mapfig one circle shape", len(fig2.layout.shapes) == 1,
      len(fig2.layout.shapes))
if fig2.layout.shapes:
    s = fig2.layout.shapes[0]
    check("mapfig circle bounds",
          (round(s.x0, 6), round(s.y0, 6), round(s.x1, 6), round(s.y1, 6))
          == (-1.0, -1.0, 3.0, 3.0), (s.x0, s.y0, s.x1, s.y1))
cent = [t for t in fig2.data
        if getattr(getattr(t, "marker", None), "symbol", None) == "x"]
check("mapfig centroid marker at (cx, cy)",
      len(cent) == 1 and list(cent[0].x) == [1.0] and list(cent[0].y) == [1.0],
      (len(cent), list(cent[0].x) if cent else None))
# equal aspect so the circle renders round
check("mapfig scaleanchor equal aspect",
      fig2.layout.yaxis.scaleanchor == "x" and fig2.layout.yaxis.scaleratio == 1,
      (fig2.layout.yaxis.scaleanchor, fig2.layout.yaxis.scaleratio))

# ---------------------------------------------------------------- filters
print("filters:")
fdf = pd.DataFrame({
    "category": ["drone"] * 4, "drone_type": ["a"] * 4, "position": ["g"] * 4,
    "size": ["small"] * 4, "color": ["red"] * 4, "cluster": [0] * 4,
    "brightness": [10.0, 100.0, 200.0, 250.0], "sharpness": [1.0] * 4,
    "area_frac": [0.001, 0.005, 0.02, 0.09], "id": [0, 1, 2, 3],
    "x": [0.0] * 4, "y": [0.0] * 4,
})
s = filters.FilterSelections(numerics={"brightness": (50.0, 210.0),
                                       "sharpness": (0.0, 10.0),
                                       "area_frac": (0.002, 0.05)})
out = filters.apply_filters(fdf, s)
check("filters brightness+area", list(out["id"]) == [1, 2], list(out["id"]))
s.categoricals = {"category": ["drone"], "cluster": [0]}
out2 = filters.apply_filters(fdf, s)
check("filters multiselect passthrough", list(out2["id"]) == [1, 2], list(out2["id"]))

# ---------------------------------------------------------------- schema
print("schema:")
check("schema categorical discovery",
      schema.categorical_columns(fdf) ==
      ["category", "cluster", "color", "drone_type", "position", "size"],
      schema.categorical_columns(fdf))
check("schema numeric discovery",
      schema.numeric_filter_columns(fdf) == ["brightness", "sharpness", "area_frac"])
# a generic dataset with no drone vocabulary at all
gdf = pd.DataFrame({"id": [0, 1, 2], "cluster": [0, 1, -1],
                    "x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 0.0],
                    "kind": ["a", "b", "a"], "score": [1.0, 2.0, 3.0]})
check("schema generic categorical discovery",
      schema.categorical_columns(gdf) == ["cluster", "kind"],
      schema.categorical_columns(gdf))
check("schema generic has no drone numerics",
      schema.numeric_filter_columns(gdf) == [])
s_g = filters.FilterSelections(categoricals={"kind": ["a"]})
check("apply_filters works on generic schema",
      list(filters.apply_filters(gdf, s_g)["id"]) == [0, 2],
      list(filters.apply_filters(gdf, s_g)["id"]))

# ---------------------------------------------------------------- overview
print("overview:")
from v2.tabs import overview  # noqa: E402

odf = pd.DataFrame({
    "id": [0, 1, 2, 3], "cluster": [5, 5, 5, 5],
    "drone_type": ["a", "a", "b", "b"], "color": ["red", "red", "red", "blue"],
    "size": ["small", "small", "small", "large"],
    "position": ["ground", "ground", "flying", "flying"],
})
check("overview _mode majority", overview._mode(odf, "drone_type") == "a")
check("overview _mode color", overview._mode(odf, "color") == "red")
# embeddings where id 2 is closest to the cluster mean
oemb = np.array([[1, 0], [0, 1], [1, 1], [1, 0.9]], dtype=float)
nearest = overview._closest_ids(oemb, odf)
check("overview closest first = id 2", int(nearest[0]) == 2, nearest.tolist())
check("overview closest count <= 8", len(nearest) <= 8, len(nearest))
check("overview closest returns member ids", set(nearest.tolist()) <= {0, 1, 2, 3})

# ---------------------------------------------------------------- masks / thumbs
print("masks/thumbs:")
from v2 import masks, thumbs  # noqa: E402

check("polygon_for ann_id=1 is a polygon",
      isinstance(masks.polygon_for(pd.Series({"ann_id": 1})), list))
check("polygon_for missing ann_id -> None",
      masks.polygon_for(pd.Series({"ann_id": 999999})) is None)
check("polygon_for no ann_id -> None", masks.polygon_for(pd.Series({"id": 0})) is None)
check("polygon_for NaN ann_id -> None",
      masks.polygon_for(pd.Series({"ann_id": float("nan")})) is None)
_r0 = pd.read_parquet(ROOT / "data" / "objects.parquet").iloc[0]
_img = thumbs.get_thumb(_r0, "full_mask")
check("thumbs full_mask returns an image", _img is not None and _img.size[0] > 0)

# ---------------------------------------------------------------- edit (excluded / undo)
print("edit:")
from v2.tabs import edit  # noqa: E402

check("edit _FIELDS has excluded yes/no",
      edit._FIELDS.get("excluded") == ["yes", "no"])
fdf2 = fdf.copy()
fdf2["excluded"] = ["no", "yes", "no", "yes"]
s_ex = filters.FilterSelections(numerics={"brightness": (0.0, 255.0),
                                          "sharpness": (0.0, 10.0),
                                          "area_frac": (0.0, 1.0)})
out_h = filters.apply_filters(fdf2, s_ex)
check("excluded hidden by default", list(out_h["id"]) == [0, 2], list(out_h["id"]))
s_ex.show_excluded = True
out_s = filters.apply_filters(fdf2, s_ex)
check("excluded shown when toggled", list(out_s["id"]) == [0, 1, 2, 3], list(out_s["id"]))
# undo helper: drops trailing k data lines, keeps header
check("undo drops trailing lines", edit._drop_last_lines(
    ["id,column,value", "0,a,b", "1,c,d"], 1) == ["id,column,value", "0,a,b"])
check("undo to header-only -> None", edit._drop_last_lines(
    ["id,column,value", "0,a,b"], 1) is None)
# functional: append writes header + rows to a temp CSV (path restored after)
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402
_tmp = Path(tempfile.mkdtemp()) / "corr.csv"
_orig = edit.CORRECTIONS_CSV
edit.CORRECTIONS_CSV = _tmp
try:
    edit._append_corrections([(0, "color", "red"), (1, "color", "blue")])
    _lines = _tmp.read_text().splitlines()
    check("append writes header + rows",
          _lines[0] == "id,column,value" and len(_lines) == 3, _lines)
    check("appended rows match batch",
          _lines[1:] == ["0,color,red", "1,color,blue"], _lines[1:])
finally:
    edit.CORRECTIONS_CSV = _orig

# ---------------------------------------------------------------- export (COCO)
print("export:")
from v2 import export  # noqa: E402

_real_img = "003bd4ce24a6c55164a490ba4e12252aba3f5f53201be950e1dfca091400d648.jpg"
exp_df = pd.DataFrame({
    "image_file": [_real_img, "missing.jpg"],
    "ann_id": [1, None],
    "bbox_x": [297, 10], "bbox_y": [347, 20], "bbox_w": [10, 30], "bbox_h": [6, 40],
    "area_px": [60, 1200],
    "category": ["drone", "drone"], "drone_type": ["quadcopter", "unsure"],
    "color": ["red", "blue"], "position": ["flying", "ground"],
    "size": ["small", "small"],
})
coco = export.build_coco(exp_df)
check("coco categories", coco["categories"] == [{"id": 1, "name": "drone"}],
      coco["categories"])
check("coco images unique per file", len(coco["images"]) == 2, coco["images"])
check("coco annotation count", len(coco["annotations"]) == 2)
_a0, _a1 = coco["annotations"]
check("coco original segmentation (ann_id=1)",
      _a0["segmentation"] == [[297, 347, 307, 347, 307, 353, 297, 353]],
      _a0["segmentation"])
check("coco original bbox/area", _a0["bbox"] == [297, 347, 10, 6] and _a0["area"] == 60)
check("coco corrected attributes carried",
      _a0["drone_type"] == "quadcopter" and _a0["color"] == "red"
      and _a0["position"] == "flying" and _a0["size"] == "small")
check("coco ann_id traceability", _a0["ann_id"] == 1)
check("coco fallback rect from bbox (no ann_id)",
      _a1["segmentation"] == [[10, 20, 40, 20, 40, 60, 10, 60]], _a1["segmentation"])
check("coco unique annotation ids", [a["id"] for a in coco["annotations"]] == [1, 2])
check("coco image dims from annotations",
      coco["images"][0]["width"] == 640 and coco["images"][0]["height"] == 640)

# ---------------------------------------------------------------- problems
print("problems:")
from v2.tabs import problems  # noqa: E402

_pemb = np.array([[1.0, 0.0], [0.9999, 0.0141], [0.0, 1.0]], dtype=float)
_pemb = _pemb / np.linalg.norm(_pemb, axis=1, keepdims=True)
_ppairs = problems.similar_pairs(_pemb)
check("similar_pairs finds the near-duplicate pair",
      [ (a, b) for a, b, _ in _ppairs ] == [(0, 1)], _ppairs)
check("similar_pairs sim > threshold", _ppairs and _ppairs[0][2] > 0.98, _ppairs)

# object 0 is type "b", far from ten "a" objects -> flagged (10 disagree)
_oemb = np.zeros((11, 2))
_oemb[0] = [0.0, 10.0]
_oemb[1:] = [1.0, 0.0]
_otypes = ["b"] + ["a"] * 10
check("type_outliers flags the lone disagreeing object",
      problems.type_outliers(_oemb, tuple(_otypes)) == [0],
      problems.type_outliers(_oemb, tuple(_otypes)))
# same layout but neighbours are 5 "a" + 5 "unsure" -> unsure ignored, 5 < 8
_otypes2 = ["b"] + ["a"] * 5 + ["unsure"] * 5
problems.type_outliers.clear()  # bare-mode st.cache_data can collide across calls
check("type_outliers ignores unsure neighbours",
      problems.type_outliers(_oemb, tuple(_otypes2)) == [],
      problems.type_outliers(_oemb, tuple(_otypes2)))

# ---------------------------------------------------------------- clustering
print("clustering:")
from v2 import clustering  # noqa: E402

_rng = np.random.default_rng(0)
_cemb = np.vstack([_rng.normal(loc=c * 8.0, scale=0.3, size=(40, 4))
                   for c in range(3)]).astype(np.float32)
_clab = clustering.kmeans_labels(_cemb, 3)
check("kmeans one label per row", len(_clab) == 120, len(_clab))
check("kmeans labels in [0, k)", set(_clab.tolist()) <= {0, 1, 2}, set(_clab.tolist()))
check("kmeans deterministic", np.array_equal(_clab, clustering.kmeans_labels(_cemb, 3)))
check("kmeans separates well-spaced blobs",
      len(set(_clab[0:40].tolist())) == 1
      and len(set(_clab[40:80].tolist())) == 1
      and len(set(_clab[80:120].tolist())) == 1
      and len({_clab[0], _clab[40], _clab[80]}) == 3,
      (_clab[0], _clab[40], _clab[80]))
check("kmeans clamps k to row count",
      len(set(clustering.kmeans_labels(_cemb, 500).tolist())) <= 120)

# ---------------------------------------------------------------- layout
print("layout:")
from v2 import layout  # noqa: E402

_rng2 = np.random.default_rng(1)
_ldf = pd.DataFrame({
    "cluster": [0] * 30 + [1] * 30,
    "x": np.concatenate([_rng2.normal(0, 0.3, 30), _rng2.normal(0.5, 0.3, 30)]),
    "y": np.concatenate([_rng2.normal(0, 0.3, 30), _rng2.normal(0.5, 0.3, 30)]),
})
_sp = layout.spread(_ldf)
_shape_ok = True
for g in (0, 1):
    dx = _sp.loc[_sp["cluster"] == g, "x"] - _ldf.loc[_ldf["cluster"] == g, "x"]
    dy = _sp.loc[_sp["cluster"] == g, "y"] - _ldf.loc[_ldf["cluster"] == g, "y"]
    _shape_ok = _shape_ok and dx.std() < 1e-9 and dy.std() < 1e-9
check("spread keeps internal shape (constant shift)", _shape_ok)
_c0 = _sp.loc[_sp["cluster"] == 0, ["x", "y"]].mean()
_c1 = _sp.loc[_sp["cluster"] == 1, ["x", "y"]].mean()
check("spread separates overlapping centroids",
      float(np.hypot(_c0["x"] - _c1["x"], _c0["y"] - _c1["y"])) > 1.0)
check("spread deterministic", np.array_equal(_sp["x"].to_numpy(),
                                             layout.spread(_ldf)["x"].to_numpy()))

# ---------------------------------------------------------------- analysis
print("analysis:")
from v2 import analysis  # noqa: E402

_arng = np.random.default_rng(3)
# three axis-aligned tight clusters (kNN stays within a cluster)
_c = np.vstack([
    np.tile([1, 0, 0, 0], (15, 1)),
    np.tile([0, 1, 0, 0], (15, 1)),
    np.tile([0, 0, 1, 0], (15, 1)),
]) + _arng.normal(0, 0.01, (45, 4))
_c = _c.astype(np.float32)
_cl = tuple([0] * 15 + [1] * 15 + [2] * 15)

_sims = analysis.similarity_to(_c, tuple(range(0, 15)))
check("similarity_to ~1 within anchor cluster", _sims[0:15].min() > 0.9, _sims[0:15].min())
check("similarity_to lower across clusters", _sims[15:].max() < _sims[0:15].min())

check("bridge_ids empty for separated clusters",
      analysis.bridge_ids(_c, _cl) == [], analysis.bridge_ids(_c, _cl))

_p = analysis.path_between(_c, 0, 14)
check("path_between within cluster endpoints", _p and _p[0] == 0 and _p[-1] == 14, _p)
check("path_between start==end is []", analysis.path_between(_c, 3, 3) == [])
check("path_between unreachable is []", analysis.path_between(_c, 0, 30) == [])

check("cluster_anchor is a member",
      analysis.cluster_anchor(_c, tuple(range(15, 30))) in range(15, 30))

_ids, _cls = selection.decode_points([
    {"customdata": [5, "centroid"]}, {"customdata": [3, "x", "c"]},
    {"customdata": None}])
check("decode splits centroid vs object", _ids == [3] and _cls == [5], (_ids, _cls))

# ---------------------------------------------------------------- fiftyone
print("fiftyone:")
from v2 import fiftyone as fo_src  # noqa: E402

_fo_df = pd.DataFrame({"image_file": ["a/img1.png", "b/img2.png"]})
_fo_map = {"img2.png": [0.0, 1.0], "img1.png": [1.0, 0.0]}
_fo_mat = fo_src.align_vectors(_fo_df["image_file"].tolist(), _fo_map)
check("align_vectors matches by basename in df order",
      _fo_mat is not None and _fo_mat.shape == (2, 2)
      and _fo_mat[0].tolist() == [1.0, 0.0] and _fo_mat[1].tolist() == [0.0, 1.0],
      _fo_mat)
_fo_miss = fo_src.align_vectors(["a/img1.png", "a/unknown.png"], _fo_map)
check("align_vectors refuses partial match", _fo_miss is None, _fo_miss)
check("duplicate_basenames finds shared images",
      fo_src.duplicate_basenames(["a/x.png", "b/x.png", "c/y.png"]) == ["x.png"],
      fo_src.duplicate_basenames(["a/x.png", "b/x.png", "c/y.png"]))
_fo_dup_df = pd.DataFrame({"image_file": ["a/img1.png", "b/img1.png", "c/img2.png"]})
_fo_dup_res, _fo_dup_reason = fo_src.load_embeddings(_fo_dup_df, "whatever")
check("load_embeddings refuses multiple objects per image",
      _fo_dup_res is None and "multiple objects" in _fo_dup_reason,
      (_fo_dup_res, _fo_dup_reason))
# fiftyone is not installed here -> loader must degrade, not raise
_fo_res, _fo_reason = fo_src.load_embeddings(_fo_df, "nope")
check("load_embeddings degrades without fiftyone", _fo_res is None and _fo_reason,
      (_fo_res, _fo_reason))
import os as _os  # noqa: E402
import sys as _sys  # noqa: E402
from v2 import data as _data  # noqa: E402
_old_env = _os.environ.pop("FIFTYONE_BRAIN", None)
_old_argv = list(_sys.argv)
check("brain_name none by default", _data.brain_name() is None, _data.brain_name())
_os.environ["FIFTYONE_BRAIN"] = "env_brain"
check("brain_name reads env", _data.brain_name() == "env_brain", _data.brain_name())
_os.environ.pop("FIFTYONE_BRAIN")
_sys.argv = ["app_v2.py", "--", "--fiftyone", "arg_brain"]
check("brain_name reads --fiftyone arg", _data.brain_name() == "arg_brain",
      _data.brain_name())
_sys.argv = _old_argv
if _old_env is not None:
    _os.environ["FIFTYONE_BRAIN"] = _old_env

# ---------------------------------------------------------------- step1 remap
print("step1 remap:")
import step1_extract as s1  # noqa: E402

_s1_old = [{"image_file": "a.png", "bbox_x": 1, "bbox_y": 2, "bbox_w": 3, "bbox_h": 4}]
_s1_new = [
    {"image_file": "a.png", "bbox_x": 1, "bbox_y": 2, "bbox_w": 3, "bbox_h": 4},
    {"image_file": "b.png", "bbox_x": 9, "bbox_y": 9, "bbox_w": 1, "bbox_h": 1},
]
_s1_old_map = {7: s1._bbox_key(_s1_old[0])}
_s1_new_map = {s1._bbox_key(r): i for i, r in enumerate(_s1_new)}
_s1_rm, _s1_drop = s1.remap_correction_rows(
    [(7, "color", "red"), (8, "size", "large"), (7, "excluded", "yes")],
    _s1_old_map, _s1_new_map)
check("remap keeps matched corrections under new ids",
      _s1_rm == [(0, "color", "red"), (0, "excluded", "yes")] and _s1_drop == 1,
      (_s1_rm, _s1_drop))
_s1_rm2, _s1_drop2 = s1.remap_correction_rows(
    [(3, "color", "red")], {3: ("a.png", 99, 99, 1, 1)}, _s1_new_map)
check("remap drops corrections whose key has no new match",
      _s1_rm2 == [] and _s1_drop2 == 1, (_s1_rm2, _s1_drop2))

# ---------------------------------------------------------------- alignment
print("alignment validation:")
_vd_df = pd.DataFrame({"id": [0, 1, 2]})
_vd_emb = np.zeros((3, 4), dtype=np.float32)
_data.validate_alignment(_vd_df, _vd_emb)
check("validate_alignment accepts id-sorted table", True)
_vd_ok = True
try:
    _data.validate_alignment(pd.DataFrame({"id": [1, 0]}), _vd_emb)
    _vd_ok = False
except ValueError:
    pass
check("validate_alignment rejects unsorted ids", _vd_ok)
_vd_ok2 = True
try:
    _data.validate_alignment(_vd_df, np.zeros((2, 4), dtype=np.float32))
    _vd_ok2 = False
except ValueError:
    pass
check("validate_alignment rejects row-count mismatch", _vd_ok2)

# ---------------------------------------------------------------- AppTest
print("AppTest smoke:")
from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(ROOT / "app_v2.py"), default_timeout=240).run()
check("app runs without exception", not at.exception,
      str(at.exception) if at.exception else "")
if not at.exception:
    shown_metric = next(m for m in at.metric if m.label == "Shown")
    check("app shows all objects by default", shown_metric.value == "4,290",
          shown_metric.value)
    check("zoom buttons present",
          sum(1 for b in at.button if b.label == "Zoom in") == 1)
    check("overview tab present",
          any(t.label == "Overview" for t in at.tabs),
          [t.label for t in at.tabs])
    check("edit scope radio present",
          any(r.label == "Apply correction to" for r in at.radio),
          [r.label for r in at.radio])
    check("problems tab present",
          any(t.label == "Problems" for t in at.tabs),
          [t.label for t in at.tabs])
    check("area filters present",
          {n.label for n in at.number_input} >= {"Min area (mask px / image px)",
                                                 "Max area (mask px / image px)"})

print()
if FAILS:
    print(f"FAILED: {len(FAILS)}: {FAILS}")
    sys.exit(1)
print("ALL COMPONENT TESTS PASSED")