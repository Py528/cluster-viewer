"""Task 3+4: color, brightness, sharpness, position and drone type per object.

color: main color name of the masked crop (gray background pixels ignored).
brightness: mean of the gray version of the context crop.
sharpness: variance of the Laplacian of the context crop.
position/type: zero-shot CLIP guesses on the context crop (threshold 0.7).
Device: cuda if available, else mps, else cpu.
"""
import cv2
import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image

GRAY_BGR = (127, 127, 127)

POSITION = {"ground": "a photo of a drone resting on the ground",
            "flying": "a photo of a drone flying in the air"}
TYPES = {"quadcopter": "a photo of a quadcopter drone",
         "hexacopter": "a photo of a hexacopter drone",
         "fixed-wing": "a photo of a fixed-wing drone",
         "helicopter": "a photo of a remote control helicopter drone"}


def color_name(h, s, v):
    """Name one HSV pixel (OpenCV ranges: h 0-179, s/v 0-255): black/white/
    gray by value+saturation, else red/orange/yellow/green/blue/purple by hue."""
    if v < 50: return "black"
    if s < 40: return "white" if v > 180 else "gray"
    if h < 10 or h >= 170: return "red"
    if h < 22: return "orange"
    if h < 35: return "yellow"
    if h < 85: return "green"
    if h < 130: return "blue"
    return "purple"


def classify_all(h, s, v):
    """Vectorized version of color_name with the same branches and order."""
    conds = [
        v < 50,
        (s < 40) & (v > 180),
        s < 40,
        (h < 10) | (h >= 170),
        h < 22,
        h < 35,
        h < 85,
        h < 130,
    ]
    return np.select(conds, ["black", "white", "gray", "red", "orange",
                             "yellow", "green", "blue"], default="purple")


def main_color(path):
    """Most common color name in a masked crop, ignoring the gray background
    pixels. Returns "gray" (with a warning) if the crop is all background."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    bg = (img[:, :, 0] == GRAY_BGR[0]) & (img[:, :, 1] == GRAY_BGR[1]) & (img[:, :, 2] == GRAY_BGR[2])
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    names = classify_all(h, s, v)
    names = names[~bg]
    if len(names) == 0:
        print(f"WARNING: {path} has only background pixels, color set to gray")
        return "gray"
    uniq, counts = np.unique(names, return_counts=True)
    return str(uniq[counts.argmax()])


def get_device():
    """Best available torch device: cuda, else mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    """Add color/brightness/sharpness (per masked/context crop) and
    position/drone_type (zero-shot CLIP on the context crop) columns to
    data/objects.parquet."""
    df = pd.read_parquet("data/objects.parquet").sort_values("id").reset_index(drop=True)
    colors, brights, sharps = [], [], []
    for _, r in df.iterrows():
        img = cv2.imread(r["context_path"], cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(r["context_path"])
        colors.append(main_color(r["masked_path"]))
        brights.append(float(img.mean()))
        sharps.append(float(cv2.Laplacian(img, cv2.CV_64F).var()))
    df["color"] = colors
    df["brightness"] = brights
    df["sharpness"] = sharps

    device = get_device()
    print(f"device: {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model = model.to(device)
    model.eval()

    @torch.no_grad()
    def guess(path, choices, threshold=0.7):
        """Zero-shot CLIP label for one crop: (label, confidence). The label
        is "unsure" when the top choice is below `threshold`."""
        img = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        a = model.encode_image(img)
        b = model.encode_text(tokenizer(list(choices.values())).to(device))
        a = a / a.norm(dim=-1, keepdim=True)
        b = b / b.norm(dim=-1, keepdim=True)
        p = (100 * a @ b.T).softmax(dim=-1)[0].cpu()
        i = int(p.argmax())
        conf = float(p[i])
        label = list(choices)[i] if conf >= threshold else "unsure"
        return label, conf

    positions, position_confs = [], []
    types, type_confs = [], []
    for _, r in df.iterrows():
        pos, pos_conf = guess(r["context_path"], POSITION)
        positions.append(pos)
        position_confs.append(pos_conf)
        typ, typ_conf = guess(r["context_path"], TYPES)
        types.append(typ)
        type_confs.append(typ_conf)
    df["position"] = positions
    df["position_conf"] = position_confs
    df["drone_type"] = types
    df["type_conf"] = type_confs

    df.to_parquet("data/objects.parquet", index=False)
    print(f"rows updated: {len(df)}")
    print("color counts:", df["color"].value_counts().to_dict())
    print("position counts:", df["position"].value_counts().to_dict())
    print("drone_type counts:", df["drone_type"].value_counts().to_dict())


if __name__ == "__main__":
    main()