import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap


COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00",
]


def parse_category(header: str) -> str:
    parts = header.split("|")
    return parts[1].strip() if len(parts) > 1 else "unknown"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UMAP visualization of ESMC protein embeddings.")
    parser.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    parser.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    parser.add_argument("--out", type=Path, default=Path("umap.png"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix = np.load(args.embeddings).astype(np.float32)
    labels = args.labels.read_text().splitlines()

    reducer = umap.UMAP(random_state=args.seed)
    coords = reducer.fit_transform(matrix)

    categories = [parse_category(l) for l in labels]
    unique_cats = sorted(set(categories), key=lambda c: categories.index(c))
    color_map = {cat: COLORS[i % len(COLORS)] for i, cat in enumerate(unique_cats)}

    fig, ax = plt.subplots(figsize=(12, 9))

    for cat in unique_cats:
        idxs = [i for i, c in enumerate(categories) if c == cat]
        xs = coords[idxs, 0]
        ys = coords[idxs, 1]
        ax.scatter(xs, ys, c=color_map[cat], label=cat, s=80, edgecolors="black", linewidth=0.5)

    for i, label in enumerate(labels):
        name = label.split("|")[0].split("_")[0]
        ax.annotate(name, (coords[i, 0], coords[i, 1]), fontsize=7, ha="center", va="bottom",
                     textcoords="offset points", xytext=(0, 5))

    ax.legend(loc="upper left", bbox_to_anchor=(1, 1), fontsize=8)
    ax.set_title("ESMC Protein Embeddings — UMAP projection")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote: {args.out}")


if __name__ == "__main__":
    main()