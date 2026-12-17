"""Task 3: color, brightness, sharpness per object.

color: main color name of the masked crop (gray background pixels ignored).
brightness: mean of the gray version of the context crop.
sharpness: variance of the Laplacian of the context crop.
"""
import cv2
import numpy as np
import pandas as pd

GRAY_BGR = (127, 127, 127)


def color_name(h, s, v):   # OpenCV ranges: h 0-179, s and v 0-255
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


def main():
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
    df.to_parquet("data/objects.parquet", index=False)
    print(f"rows updated: {len(df)}")
    print("color counts:", df["color"].value_counts().to_dict())


if __name__ == "__main__":
    main()