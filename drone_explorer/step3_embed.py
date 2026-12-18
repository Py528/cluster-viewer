"""Task 5: DINOv2 embeddings of the masked crops -> data/embeddings.npy.

Table is sorted by id first; row i of embeddings.npy is object id i.
Device: cuda if available, else mps, else cpu.
"""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T


def get_device():
    """Best available torch device: cuda, else mps, else cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    """DINOv2 embeddings of the masked crops -> data/embeddings.npy.

    The table is sorted by id first, so row i of the .npy is object id i.
    """
    df = pd.read_parquet("data/objects.parquet").sort_values("id").reset_index(drop=True)
    device = get_device()
    print(f"device: {device}")
    model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
    model = model.to(device)
    model.eval()
    tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def embed(paths, batch=32):
        """Batched DINOv2 features of the given crop paths, each row
        L2-normalised (unit norm, so dot product == cosine)."""
        out = []
        for i in range(0, len(paths), batch):
            x = torch.stack([tf(Image.open(p).convert("RGB"))
                             for p in paths[i:i + batch]]).to(device)
            out.append(model(x).cpu().numpy())
            print("embedded", min(i + batch, len(paths)), "of", len(paths))
        e = np.concatenate(out).astype("float32")
        return e / np.linalg.norm(e, axis=1, keepdims=True)

    emb = embed(list(df["masked_path"]))
    np.save("data/embeddings.npy", emb)
    print(f"embeddings shape: {emb.shape}")


if __name__ == "__main__":
    main()