# Drone Dataset Explorer: build specification

## 0. For the human (do not paste this part into the LLM)

**Check this first.** FiftyOne (open source, `pip install fiftyone`) already shows images with segmentation masks, filters by attributes and plots embeddings. If that is enough, you do not need to build anything. Build this spec if you want the radius keep/remove, bridge and path features in your own simple app.

**How to use this with a small local LLM**
1. Start a new chat for every task in section 8.
2. Paste section 1 (rules), section 3 (data contract) and the ONE task you are on, plus any section that task names.
3. Run the task's test. Only move on when it passes.
4. If it fails, paste the full error and the one file that failed. Ask for the whole corrected file.
5. Save working versions with `git commit` after every task.

---

## 1. Rules for the LLM

- Write one file at a time. Always give the complete file, never "rest stays the same".
- Use only the libraries in section 2. Do not add others.
- Do not rename files, functions or columns.
- Copy the code blocks in this spec exactly, then add only what is missing.
- No classes unless needed. Use plain functions.
- Every script must print what it did, including row counts.
- All paths are relative to the project folder.

## 2. Setup

Python 3.10 or newer.

`requirements.txt`:
```
streamlit>=1.35
plotly
pandas
pyarrow
numpy
scipy
scikit-learn>=1.3
umap-learn
opencv-python
pillow
pycocotools
torch
torchvision
open_clip_torch
```

Folder layout:
```
drone_explorer/
  requirements.txt
  make_fake_data.py
  step1_extract.py
  step2_attributes.py
  step3_embed.py
  step4_cluster.py
  analysis.py
  app.py
  data/
    images/            input images
    annotations.json   input, COCO format
    crops/             made by step1
    objects.parquet    made by step1, updated by steps 2 and 4
    embeddings.npy     made by step3
    corrections.csv    made by the app
```

Run order:
```
python make_fake_data.py      (only for testing)
python step1_extract.py
python step2_attributes.py
python step3_embed.py
python step4_cluster.py
streamlit run app.py
```

The first run of steps 2 and 3 downloads model weights, so it needs internet once.

## 3. Data contract

One row = one drone object (not one image). An image with 3 drones gives 3 rows.

`data/objects.parquet` columns:

| column | type | made by | meaning |
|---|---|---|---|
| id | int | step1 | 0,1,2... also the row number in embeddings.npy |
| image_file | str | step1 | file name inside data/images |
| category | str | step1 | COCO category name |
| bbox_x, bbox_y, bbox_w, bbox_h | int | step1 | box in pixels |
| area_px | int | step1 | mask pixel count |
| area_frac | float | step1 | mask pixels / image pixels |
| size | str | step1 | small, medium, large |
| context_path | str | step1 | crop with background |
| masked_path | str | step1 | crop with background painted gray |
| color | str | step2 | main color of the drone |
| brightness | float | step2 | 0 to 255 |
| sharpness | float | step2 | higher is sharper |
| position | str | step2 | ground, flying, unsure |
| position_conf | float | step2 | 0 to 1 |
| drone_type | str | step2 | quadcopter, fixed-wing, hexacopter, helicopter, unsure |
| type_conf | float | step2 | 0 to 1 |
| cluster | int | step4 | -1 means noise / outlier |
| x, y | float | step4 | 2D map position |

`data/embeddings.npy`: float32, shape (number of objects, 384), every row has length 1.

Size rule, using area_px: small is below 32*32, medium is below 96*96, large is the rest.

## 4. Why there are two crops

- **context crop**: keeps sky or ground around the drone. Used to guess ground vs flying.
- **masked crop**: only the drone. Used for color and clustering, so clusters group by drone and not by background.

## 5. Key code (copy exactly)

### 5.1 Reading COCO masks (step1)
```python
from pycocotools.coco import COCO
coco = COCO("data/annotations.json")
for ann in coco.loadAnns(coco.getAnnIds()):
    info = coco.loadImgs(ann["image_id"])[0]
    name = coco.loadCats(ann["category_id"])[0]["name"]
    mask = coco.annToMask(ann)   # HxW array of 0 and 1
```

### 5.2 Making crops (step1)
```python
def make_crops(img, mask, pad=0.5):
    ys, xs = mask.nonzero()
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    h, w = mask.shape
    context = img[max(0, y0 - py):min(h, y1 + py), max(0, x0 - px):min(w, x1 + px)]
    masked = img.copy()
    masked[mask == 0] = (127, 127, 127)
    masked = masked[y0:y1, x0:x1]
    return context, masked
```
Skip any annotation whose mask is empty. Print how many were skipped.

### 5.3 Color (step2)
```python
def color_name(h, s, v):   # OpenCV ranges: h 0-179, s and v 0-255
    if v < 50: return "black"
    if s < 40: return "white" if v > 180 else "gray"
    if h < 10 or h >= 170: return "red"
    if h < 22: return "orange"
    if h < 35: return "yellow"
    if h < 85: return "green"
    if h < 130: return "blue"
    return "purple"
```
Read the masked crop, convert with `cv2.cvtColor(img, cv2.COLOR_BGR2HSV)`, ignore pixels that are exactly BGR (127,127,127), name every other pixel, take the most common name.

brightness = mean of the gray version of the context crop.
sharpness = `cv2.Laplacian(gray, cv2.CV_64F).var()`.

### 5.4 Zero-shot guess for position and type (step2)
```python
import torch, open_clip
from PIL import Image

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32", pretrained="laion2b_s34b_b79k")
tokenizer = open_clip.get_tokenizer("ViT-B-32")
model.eval()

POSITION = {"ground": "a photo of a drone resting on the ground",
            "flying": "a photo of a drone flying in the air"}
TYPES = {"quadcopter": "a photo of a quadcopter drone",
         "hexacopter": "a photo of a hexacopter drone",
         "fixed-wing": "a photo of a fixed-wing drone",
         "helicopter": "a photo of a remote control helicopter drone"}

@torch.no_grad()
def guess(path, choices, threshold=0.7):
    img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0)
    a = model.encode_image(img)
    b = model.encode_text(tokenizer(list(choices.values())))
    a = a / a.norm(dim=-1, keepdim=True)
    b = b / b.norm(dim=-1, keepdim=True)
    p = (100 * a @ b.T).softmax(dim=-1)[0]
    i = int(p.argmax())
    conf = float(p[i])
    label = list(choices)[i] if conf >= threshold else "unsure"
    return label, conf
```
Use the context crop for both. These are **guesses**. Very small drones will often be wrong. The app lets the user correct them.

### 5.5 Embeddings (step3)
```python
import numpy as np, torch
from PIL import Image
from torchvision import transforms as T

model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
model.eval()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

@torch.no_grad()
def embed(paths, batch=32):
    out = []
    for i in range(0, len(paths), batch):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i+batch]])
        out.append(model(x).numpy())
        print("embedded", min(i + batch, len(paths)), "of", len(paths))
    e = np.concatenate(out).astype("float32")
    return e / np.linalg.norm(e, axis=1, keepdims=True)
```
Sort the table by `id` first. Use `masked_path`.

### 5.6 Clustering and map (step4)
```python
import umap
from sklearn.cluster import HDBSCAN

reduced = umap.UMAP(n_components=10, metric="cosine", min_dist=0.0,
                    random_state=42).fit_transform(emb)
df["cluster"] = HDBSCAN(min_cluster_size=15).fit_predict(reduced)
xy = umap.UMAP(n_components=2, metric="cosine", random_state=42).fit_transform(emb)
df["x"], df["y"] = xy[:, 0], xy[:, 1]
```

### 5.7 analysis.py
```python
import numpy as np
from scipy.sparse.csgraph import dijkstra
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

def similarity_to(emb, anchor_ids):
    c = emb[anchor_ids].mean(axis=0)
    c = c / np.linalg.norm(c)
    return emb @ c          # one value per object, higher = closer

def bridge_ids(emb, clusters, k=10):
    k = min(k + 1, len(emb))
    nn = NearestNeighbors(n_neighbors=k, metric="cosine").fit(emb)
    _, idx = nn.kneighbors(emb)
    result = []
    for i, row in enumerate(idx):
        seen = {int(clusters[j]) for j in row if clusters[j] != -1}
        if len(seen) >= 2:
            result.append(i)
    return result

def path_between(emb, start, end, k=10):
    g = kneighbors_graph(emb, min(k, len(emb) - 1), mode="distance", metric="cosine")
    _, prev = dijkstra(g, directed=False, indices=start, return_predecessors=True)
    if start != end and prev[end] < 0:
        return []
    path = [end]
    while path[-1] != start:
        path.append(int(prev[path[-1]]))
    return path[::-1]
```
For a path between two clusters, start and end are the object in each cluster with the highest `similarity_to` that cluster.

## 6. The interface (app.py)

```
+----------------+--------------------------------------------+
| SIDEBAR        | counts: shown / total, clusters, outliers  |
| filters        +--------------------------------------------+
| color map by   |                                            |
| radius tool    |              2D MAP (scatter)              |
| view toggles   |                                            |
|                +--------------------------------------------+
|                | tabs: Gallery | Charts | Path | Edit       |
+----------------+--------------------------------------------+
```

### 6.1 Sidebar
1. Multiselect filters: category, drone_type, position, size, color, cluster. Empty means "all".
2. Sliders: brightness range, sharpness range.
3. "Color map by": cluster, drone_type, position, size, color, category.
4. Radius tool:
   - "Anchor": `none`, `current selection`, or a cluster number.
   - "Similarity threshold": slider 0.0 to 1.0, default 0.7.
   - "Mode": `keep inside` or `remove inside`.
   - Show text: "N objects are inside the radius".
5. Checkboxes: "Only outliers" (cluster == -1), "Only bridges".

Filters are combined with AND. Compute similarity, bridges and paths on ALL objects, then filter what is shown.

### 6.2 Map with selection
```python
fig = px.scatter(view, x="x", y="y", color=view[color_by].astype(str),
                 custom_data=["id"], render_mode="webgl",
                 hover_data=["category", "size", "color", "position", "cluster"])
event = st.plotly_chart(fig, on_select="rerun", key="map",
                        selection_mode=("points", "box", "lasso"))
ids = [int(p["customdata"][0]) for p in event.selection.points]
if ids:
    st.session_state["selected"] = ids
```
Add a "Clear selection" button that empties `st.session_state["selected"]`.

### 6.3 Tabs
- **Gallery**: thumbnails of the selected objects, or of all shown objects if nothing is selected. 6 per row, 60 per page. Caption: id, type, cluster, similarity. A toggle switches between context crop, masked crop, and full image with the box drawn.
- **Charts**: bar charts of counts for size, color, position, drone_type. One heat table: cluster (rows) by size (columns).
- **Path**: pick cluster A and cluster B, show the chain of thumbnails from A to B.
- **Edit**: for selected objects, choose a new drone_type, position or color and press "Save correction". Append `id,column,value` to `data/corrections.csv`. On every load, apply corrections over the table.
- Add a download button: CSV of the shown objects.

Use `@st.cache_data` for loading the table and embeddings. Call `st.cache_data.clear()` after saving a correction.

## 7. Fake data for testing

`make_fake_data.py` creates 200 images of 640x480 in `data/images`, plus `data/annotations.json`.
- Background: top half light blue (sky), bottom half brown (ground).
- One "drone" per image: a plus shape with 4 circles at the ends.
- Random color from red, blue, black, white. Random half-width from 10 to 80 pixels.
- Placed in the sky or on the ground.
- COCO polygon: a rectangle around the shape is good enough for testing.
- One category: `{"id": 1, "name": "drone"}`.
- Use `random.seed(1)`.

COCO shape:
```json
{"images": [{"id": 1, "file_name": "0001.jpg", "width": 640, "height": 480}],
 "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "iscrowd": 0,
   "area": 400, "bbox": [10, 10, 20, 20],
   "segmentation": [[10,10, 30,10, 30,30, 10,30]]}],
 "categories": [{"id": 1, "name": "drone"}]}
```

## 8. Tasks, in order

| # | Give the LLM | Build | Passes when |
|---|---|---|---|
| 1 | §2, §7 | requirements.txt, make_fake_data.py | 200 images and annotations.json exist |
| 2 | §3, §5.1, §5.2 | step1_extract.py | parquet has 200 rows, crops open |
| 3 | §3, §5.3 | step2_attributes.py (color, brightness, sharpness only) | colors mostly match the images |
| 4 | §5.4 and your step2 file | add position and type | new columns filled, no errors |
| 5 | §3, §5.5 | step3_embed.py | shape is (200, 384) |
| 6 | §3, §5.6 | step4_cluster.py | cluster, x, y columns exist, cluster count printed |
| 7 | §5.7 | analysis.py | an object's similarity to itself is about 1.0 |
| 8 | §3, §6.2 | app.py with map only | map shows, lasso prints ids |
| 9 | §6.1 filters and your app.py | add filters | counts change correctly |
| 10 | §6.3 Gallery and your app.py | add gallery | selected points show their images |
| 11 | §6.1 radius, §5.7, app.py | add radius tool | higher threshold means fewer inside |
| 12 | §6.1 toggles, §6.3 Path, app.py | outliers, bridges, path | each shows results or says none found |
| 13 | §6.3 Charts, Edit, app.py | charts, corrections, download | a correction survives a restart |

## 9. Using your real dataset

- Put images in `data/images` and your COCO file at `data/annotations.json`, then run steps 1 to 4.
- If you have mask PNGs or YOLO labels instead of COCO, ask the LLM for a `convert_to_coco.py` and give it one example label file.
- Delete `corrections.csv` whenever you re-run step1, because ids can change.

## 10. Common problems

| problem | fix |
|---|---|
| Everything is cluster -1 | lower `min_cluster_size` to 5 |
| One giant cluster | in the first UMAP call, try `n_neighbors=5`, then 30, and compare the galleries |
| Threshold 0.7 keeps everything or nothing | move the slider, good values differ per dataset |
| Position guesses are bad | correct them in Edit; later train a small classifier on corrected rows |
| App is slow above 50,000 objects | plot a random sample of 20,000, keep filtering on all |
| Out of memory in step3 | set `batch=8` |

## 11. Later ideas (only after all tasks pass)

- Text search ("red drone on grass") using CLIP embeddings of the crops.
- Near-duplicate finder: pairs with similarity above 0.98.
- Compare two embedding models side by side.
- Nested clusters and automatic cluster names.
- Show the segmentation mask outline on the full image.