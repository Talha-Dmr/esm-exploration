"""Hidden state probing: track how functional understanding emerges across ESMC layers.

Extracts hidden states from all transformer layers for every protein in the dataset,
computes pairwise cosine similarity at each layer, and compares with the final embedding
layer to see which layers first capture functional relationships.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe hidden states across ESMC layers.")
    parser.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    parser.add_argument("--max-proteins", type=int, default=20, help="Limit number of proteins for speed.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("layer_probing.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = read_fasta(args.fasta)[: args.max_proteins]
    labels = [h.split("|")[0] for h, _ in entries]
    sequences = [s for _, s in entries]
    n_proteins = len(entries)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")

    model = ESMC_300M_202412(device=device, use_flash_attn=False)

    # Extract hidden states for all proteins
    all_hidden = []  # list of (n_layers, L, 960) numpy arrays

    with torch.inference_mode():
        for i, (label, seq) in enumerate(zip(labels, sequences)):
            protein = ESMProtein(sequence=seq)
            encoded = model.encode(protein)
            output = model.logits(encoded, LogitsConfig(return_hidden_states=True))
            hs = output.hidden_states  # (n_layers, 1, L+2, 960)

            # Mean-pool over residues (skip start/end tokens)
            residue_hs = hs[:, 0, 1 : len(seq) + 1, :]  # (n_layers, L, 960)
            mean_hs = residue_hs.mean(dim=1).cpu().numpy().astype(np.float32)  # (n_layers, 960)
            all_hidden.append(mean_hs)

            if (i + 1) % 5 == 0:
                print(f"  [{i + 1}/{n_proteins}] {label}")

    n_layers = all_hidden[0].shape[0]
    print(f"\nlayers: {n_layers}, proteins: {n_proteins}")

    # For each layer, compute pairwise cosine similarity matrix
    layer_sims = np.zeros((n_layers, n_proteins, n_proteins), dtype=np.float32)

    for layer_idx in range(n_layers):
        layer_matrix = np.stack([h[layer_idx] for h in all_hidden], axis=0)
        faiss.normalize_L2(layer_matrix)
        layer_sims[layer_idx] = layer_matrix @ layer_matrix.T

    # Reference: last layer (output embedding)
    ref_sim = layer_sims[-1]

    # 1. Correlation of each layer's similarity matrix with reference
    # Flatten upper triangle
    tri_mask = np.triu(np.ones((n_proteins, n_proteins), dtype=bool), k=1)
    ref_flat = ref_sim[tri_mask]

    correlations = []
    for layer_idx in range(n_layers):
        layer_flat = layer_sims[layer_idx][tri_mask]
        corr = np.corrcoef(layer_flat, ref_flat)[0, 1]
        correlations.append(corr)

    # 2. For each layer, measure how well it separates functional categories
    # Use silhouette-like: mean intra-family sim - mean inter-family sim
    # Extract functional category from full header (third field after |)
    categories = [h.split("|")[2].strip() if len(h.split("|")) > 2 else "unknown" for h, _ in entries]
    unique_cats = sorted(set(categories))
    cat_indices = {c: [i for i, cat in enumerate(categories) if cat == c] for c in unique_cats}
    print(f"categories: {dict((c, len(idxs)) for c, idxs in cat_indices.items())}")

    separation_scores = []
    for layer_idx in range(n_layers):
        intra_sims = []
        inter_sims = []
        sim = layer_sims[layer_idx]
        for c, indices in cat_indices.items():
            if len(indices) < 2:
                continue
            for i in range(len(indices)):
                for j in range(i + 1, len(indices)):
                    intra_sims.append(sim[indices[i], indices[j]])

        for fi, c1 in enumerate(unique_cats):
            for c2 in unique_cats[fi + 1 :]:
                for i in cat_indices[c1]:
                    for j in cat_indices[c2]:
                        inter_sims.append(sim[i, j])

        if intra_sims and inter_sims:
            intra_mean = np.mean(intra_sims)
            inter_mean = np.mean(inter_sims)
            separation_scores.append(intra_mean - inter_mean)
        else:
            separation_scores.append(0.0)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # A: Correlation with final layer
    ax = axes[0, 0]
    ax.plot(range(n_layers), correlations, "o-", markersize=4, linewidth=1.5, color="#1f77b4")
    ax.axhline(y=0, color="gray", linestyle="--", alpha=0.3)
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Pearson r with final layer similarity")
    ax.set_title("When does each layer converge to the final representation?")

    # Highlight inflection point (where correlation crosses 0.95)
    for i in range(n_layers):
        if correlations[i] >= 0.95:
            ax.axvline(x=i, color="#d62728", linestyle="--", alpha=0.5)
            ax.annotate(f"r≥0.95 at layer {i}", (i, 0.1), fontsize=9,
                        color="#d62728", ha="right", rotation=90)
            break

    # B: Family separation score
    ax = axes[0, 1]
    ax.plot(range(n_layers), separation_scores, "o-", markersize=4, linewidth=1.5, color="#2ca02c")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Intra-family sim − Inter-family sim")
    ax.set_title("Functional family separation across layers")

    # C: Similarity matrix heatmap for key layers
    key_layers = [0, n_layers // 4, n_layers // 2, n_layers - 1]
    fig2, axes2 = plt.subplots(2, 2, figsize=(12, 11))

    for plot_idx, layer_idx in enumerate(key_layers):
        ax = axes2[plot_idx // 2, plot_idx % 2]
        im = ax.imshow(layer_sims[layer_idx], cmap="coolwarm", vmin=-0.5, vmax=1.0, origin="lower")
        ax.set_title(f"Layer {layer_idx} similarity")
        ax.set_xticks(range(n_proteins))
        ax.set_xticklabels(labels, rotation=90, fontsize=5)
        ax.set_yticks(range(n_proteins))
        ax.set_yticklabels(labels, fontsize=5)
        plt.colorbar(im, ax=ax, shrink=0.8)

    fig2.suptitle("ESMC representational similarity across layers", fontsize=13)
    fig2.tight_layout()
    fig2.savefig("layer_similarity_heatmaps.png", dpi=150)
    print("wrote: layer_similarity_heatmaps.png")

    # D: Top layer contributions to specific protein pairs
    ax = axes[1, 0]
    # Pick a few interesting pairs
    interesting_pairs = []
    for i in range(n_proteins):
        for j in range(i + 1, n_proteins):
            interesting_pairs.append((i, j, ref_sim[i, j]))
    interesting_pairs.sort(key=lambda x: -x[2])

    # Plot per-layer sim for top pairs
    for i, j, sim in interesting_pairs[:3]:
        pair_sims = layer_sims[:, i, j]
        ax.plot(range(n_layers), pair_sims, linewidth=1.5, alpha=0.8,
                label=f"{labels[i]}—{labels[j]} (final={sim:.2f})")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Similarity trajectory for top-3 related pairs")
    ax.legend(fontsize=7)

    # E: Which pairs diverge most across layers?
    ax = axes[1, 1]
    # Pick pairs that change most from layer 0 to final
    changes = []
    for i in range(n_proteins):
        for j in range(i + 1, n_proteins):
            delta = abs(layer_sims[-1, i, j] - layer_sims[0, i, j])
            changes.append((i, j, delta, layer_sims[-1, i, j]))
    changes.sort(key=lambda x: -x[2])
    for i, j, delta, final_sim in changes[:3]:
        ax.plot(range(n_layers), layer_sims[:, i, j], linewidth=1.5, alpha=0.8,
                label=f"{labels[i]}—{labels[j]} (Δ={delta:.2f}, final={final_sim:.2f})")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Cosine similarity")
    ax.set_title("Most dynamic pairs (largest change across layers)")
    ax.legend(fontsize=7)

    fig.suptitle(f"ESMC Hidden State Probing ({n_proteins} proteins, {n_layers} layers)", fontsize=13)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote: {args.out}")

    # Print summary
    print(f"\nCorrelation with final layer:")
    for layer_idx in [0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1]:
        print(f"  layer {layer_idx:2d}: r={correlations[layer_idx]:.4f}  separation={separation_scores[layer_idx]:.4f}")

    # Layer where correlation first exceeds 0.9 and 0.95
    for threshold in [0.9, 0.95, 0.99]:
        for i in range(n_layers):
            if correlations[i] >= threshold:
                print(f"  r ≥ {threshold} at layer {i}")
                break


if __name__ == "__main__":
    main()