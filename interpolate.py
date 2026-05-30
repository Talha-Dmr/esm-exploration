"""Embedding-space interpolation between two proteins.

Linearly interpolates (lerp) between two protein embeddings and finds
the nearest real protein at each interpolation step. Reveals what lies
"between" two proteins in ESMC's learned representation space.
"""

import argparse
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
import torch
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein, LogitsConfig

from embed_batch import read_fasta


def embed_sequence(model, sequence: str, device) -> np.ndarray:
    with torch.inference_mode():
        protein = ESMProtein(sequence=sequence)
        encoded = model.encode(protein)
        output = model.logits(encoded, LogitsConfig(return_embeddings=True))
        residue = output.embeddings[:, 1 : len(sequence) + 1, :]
        mean = residue.mean(dim=1).squeeze(0).detach().cpu().numpy()
    return mean.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interpolate between two protein embeddings.")
    parser.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    parser.add_argument("--a", default="HBA_HUMAN", help="Start protein label prefix.")
    parser.add_argument("--b", default="HBB_HUMAN", help="End protein label prefix.")
    parser.add_argument("--steps", type=int, default=10, help="Number of interpolation steps.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("interpolation.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = read_fasta(args.fasta)

    seq_a = seq_b = None
    name_a = name_b = ""
    for h, s in entries:
        if h.startswith(args.a):
            name_a = h.split("|")[0]
            seq_a = s
        if h.startswith(args.b):
            name_b = h.split("|")[0]
            seq_b = s

    if seq_a is None or seq_b is None:
        raise SystemExit(f"Could not find both '{args.a}' and '{args.b}'")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model = ESMC_300M_202412(device=device, use_flash_attn=False)

    # Embed the two endpoints
    emb_a = embed_sequence(model, seq_a, device)
    emb_b = embed_sequence(model, seq_b, device)

    # Build FAISS index of all proteins in dataset
    all_sequences = [s for _, s in entries]
    all_labels = [h.split("|")[0] for h, _ in entries]
    all_embs = []

    for seq in all_sequences:
        all_embs.append(embed_sequence(model, seq, device))

    all_matrix = np.stack(all_embs, axis=0)
    faiss.normalize_L2(all_matrix)
    index = faiss.IndexFlatIP(all_matrix.shape[1])
    index.add(all_matrix)

    # Interpolate
    alpha_values = np.linspace(0, 1, args.steps)
    interpolated = []
    nearest_labels = []

    for alpha in alpha_values:
        interp = (1 - alpha) * emb_a + alpha * emb_b
        query = interp.reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(query)
        distances, indices = index.search(query, 2)
        interpolated.append(query.flatten())
        nearest_labels.append((all_labels[indices[0][0]], distances[0][0]))

    # Cosine similarity between consecutive interpolation points
    interp_matrix = np.stack(interpolated, axis=0)
    faiss.normalize_L2(interp_matrix)

    # UMAP-like: just show them along the path
    print(f"\nInterpolation path: {name_a} → {name_b}\n")
    print(f"{'α':>6s}  {'nearest protein':>14s}  {'cosine_to_interp':>16s}")
    print("-" * 45)
    for i, alpha in enumerate(alpha_values):
        label, cos = nearest_labels[i]
        marker = ""
        if label == name_a or label == name_b:
            marker = "  <-- endpoint"
        print(f"{alpha:6.3f}  {label:>14s}  {cos:16.4f}{marker}")
    print(f"\nCosine distance between {name_a} and {name_b}: "
          f"{float(np.dot(interp_matrix[0], interp_matrix[-1])):.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(8, 6))
    xs = alpha_values
    for i in range(len(nearest_labels)):
        label, cos = nearest_labels[i]
        alpha = 1.0 - abs(alpha_values[i] - 0.5) * 2
        ax.annotate(label, (xs[i], cos),
                    fontsize=8, ha="center", va="bottom",
                    textcoords="offset points", xytext=(0, 5),
                    alpha=0.3 + 0.7 * alpha)

    ax.scatter(xs, [c for _, c in nearest_labels], c=xs, cmap="coolwarm", s=60, edgecolors="black", linewidth=0.5)
    ax.set_xlabel("Interpolation alpha (0 = start, 1 = end)")
    ax.set_ylabel("Cosine similarity: nearest real protein")
    ax.set_title(f"Embedding interpolation: {name_a} → {name_b}")
    ax.set_ylim(0, 1.05)

    # Color bar
    sm = plt.cm.ScalarMappable(cmap="coolwarm")
    sm.set_array(xs)
    cbar = fig.colorbar(sm, ax=ax)
    cbar.set_label("alpha")

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nwrote: {args.out}")


if __name__ == "__main__":
    main()