"""Static vocabulary of the app: paths, palettes, tunables.

Depends on nothing else in v2 — every other module may import this one.
"""
from pathlib import Path

DATA_DIR = Path("data")
IMAGES_DIR = DATA_DIR / "images"
OBJECTS_PARQUET = DATA_DIR / "objects.parquet"
EMBEDDINGS_NPY = DATA_DIR / "embeddings.npy"
CORRECTIONS_CSV = DATA_DIR / "corrections.csv"
ANNOTATIONS_JSON = DATA_DIR / "annotations.json"

GALLERY_PER_PAGE = 60
GALLERY_COLS = 6
MAP_SAMPLE_LIMIT = 20_000
KNN_K = 10
BRIDGE_LIMIT = 30_000

ZOOM_FACTOR = 0.6        # zoom-in multiplies the half-extent; zoom-out divides
EXTENT_PAD_FRAC = 0.05   # padding of the full extent, per axis

# Colorblind-safe palette (plotly "Safe" scheme).
PALETTE = [
    "#88CCEE", "#44AA99", "#117733", "#332288", "#DDAA33",
    "#EE6677", "#CCBB44", "#AA4499", "#999933", "#0077BB",
]

CATEGORICAL_COLS = ["category", "drone_type", "position", "size", "color", "cluster"]
COLOR_MAP_BY = ["cluster", "drone_type", "position", "size", "color", "category"]
EDITABLE_COLS = {
    "drone_type": ["quadcopter", "fixed-wing", "hexacopter", "helicopter", "unsure"],
    "position": ["ground", "flying", "unsure"],
    "color": ["black", "white", "gray", "red", "orange", "yellow", "green", "blue", "purple"],
}
GALLERY_MODES = {"context crop": "context", "masked crop": "masked",
                 "full image with box": "full",
                 "full image with mask outline": "full_mask"}