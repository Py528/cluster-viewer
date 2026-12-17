"""super_config.json behaviour tests.

Verifies the robustness contract: missing file -> defaults; partial/modified
file -> merged over defaults (untouched sections keep defaults); components
actually read the values. Run from drone_explorer/:

    ../.venv/bin/python tests/test_super_config.py
"""
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from v2 import config, mapfig  # noqa: E402

CFG = ROOT / "super_config.json"
BAK = ROOT / "super_config.json.bak"
FAILS = []


def check(name, cond, detail=""):
    print(("  ok  " if cond else " FAIL ") + name + ("" if cond else f" {detail}"))
    if not cond:
        FAILS.append(name)


def reload():
    config._cache["mtime"] = None
    config._cache["ns"] = None


# back up the real config for the duration
if CFG.exists():
    shutil.copy(CFG, BAK)

try:
    # --- 1. missing file -> defaults -------------------------------
    if CFG.exists():
        CFG.unlink()
    reload()
    c = config.cfg()
    check("missing file -> gallery.cols default", c.gallery.cols == 6, c.gallery.cols)
    check("missing file -> marker_size default", c.map.marker_size == 5)
    check("missing file -> threshold default", c.radius.threshold_default == 0.7)
    check("missing file -> knn_k default", c.analysis.knn_k == 10)

    # --- 2. modified file -> merged over defaults -----------------
    CFG.write_text(json.dumps({
        "_help": "test",
        "gallery": {"cols": 3, "per_page": 10},
        "map": {"marker_size": 9, "height": 700},
        "appearance": {"palette": ["#111111", "#222222"]},
        "radius": {"threshold_default": 0.3, "all_rings_default": False},
        "filters": {"brightness_max": 100.0},
    }))
    reload()
    c = config.cfg()
    check("merged gallery.cols", c.gallery.cols == 3 and c.gallery.per_page == 10)
    check("merged map.marker_size/height", c.map.marker_size == 9 and c.map.height == 700)
    check("merged palette", c.appearance.palette == ["#111111", "#222222"])
    check("merged radius", c.radius.threshold_default == 0.3 and c.radius.all_rings_default is False)
    check("merged filters.brightness_max", c.filters.brightness_max == 100.0)
    check("untouched map.sample_limit keeps default", c.map.sample_limit == 20000)
    check("untouched analysis.knn_k keeps default", c.analysis.knn_k == 10)
    check("_help key ignored", not hasattr(c, "_help"))

    # --- 3. components reflect the values --------------------------
    mdf = pd.DataFrame({"id": [0, 1, 2], "x": [0., 1., 2.], "y": [0., 1., 0.],
                        "cluster": [0, 1, -1], "drone_type": ["a", "b", "c"],
                        "color": ["red", "blue", "green"]})
    fig = mapfig.build_map_figure(mdf, "cluster")
    check("mapfig height from config", fig.layout.height == 700, fig.layout.height)
    check("mapfig marker_size from config", fig.data[0].marker.size == 9,
          fig.data[0].marker.size)
    used = {t.marker.color for t in fig.data
            if getattr(t, "marker", None) and isinstance(getattr(t.marker, "color", None), str)
            and t.marker.color.startswith("#")}
    check("mapfig palette from config", used <= {"#111111", "#222222"}, used)

    # --- 4. end-to-end AppTest with modified config ----------------
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app_v2.py"), default_timeout=240).run()
    check("AppTest runs with modified config", not at.exception,
          str(at.exception) if at.exception else "")

    # --- 5. malformed file -> defaults (no crash) ------------------
    CFG.write_text("{ this is not valid json ")
    reload()
    c = config.cfg()
    check("malformed json -> defaults", c.gallery.cols == 6 and c.map.marker_size == 5)

finally:
    if BAK.exists():
        shutil.copy(BAK, CFG)
        BAK.unlink()
    reload()

print()
if FAILS:
    print(f"FAILED: {FAILS}")
    sys.exit(1)
print("CONFIG TESTS PASSED")