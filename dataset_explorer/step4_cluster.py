"""Task 6: UMAP + HDBSCAN clustering and a 2D map.

Adds cluster, x, y columns to data/objects.parquet.
"""
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import HDBSCAN


def main():
    """UMAP(10d) + HDBSCAN clustering and a 2D UMAP map; adds the cluster,
    x and y columns to data/objects.parquet. Asserts the embeddings row
    count matches the table."""
    df = pd.read_parquet("data/objects.parquet").sort_values("id").reset_index(drop=True)
    emb = np.load("data/embeddings.npy")
    assert emb.shape[0] == len(df), f"embeddings {emb.shape} vs {len(df)} rows"

    reduced = umap.UMAP(n_components=10, metric="cosine", min_dist=0.0,
                        random_state=42).fit_transform(emb)
    df["cluster"] = HDBSCAN(min_cluster_size=15).fit_predict(reduced)
    xy = umap.UMAP(n_components=2, metric="cosine", random_state=42).fit_transform(emb)
    df["x"], df["y"] = xy[:, 0], xy[:, 1]

    df.to_parquet("data/objects.parquet", index=False)
    counts = df["cluster"].value_counts().sort_index()
    print(f"rows: {len(df)}")
    print(f"clusters: {sorted(set(df['cluster'].tolist()))}")
    print(f"cluster sizes: {counts.to_dict()}")
    print(f"outliers (cluster -1): {int((df['cluster'] == -1).sum())}")


if __name__ == "__main__":
    main()