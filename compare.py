import argparse
from pathlib import Path

import faiss
import matplotlib.pyplot as plt
import numpy as np
from Bio.Align import PairwiseAligner

from embed_batch import read_fasta


def pairwise_sequence_identity(sequences: list[str]) -> np.ndarray:
    """Compute pairwise global sequence identity matrix (0–1)."""
    n = len(sequences)
    matrix = np.eye(n, dtype=np.float32)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 1
    aligner.mismatch_score = 0
    aligner.open_gap_score = 0
    aligner.extend_gap_score = 0

    for i in range(n):
        for j in range(i + 1, n):
            score = aligner.score(sequences[i], sequences[j])
            # Normalize by the average alignment length of self-alignments
            len_i = aligner.score(sequences[i], sequences[i])
            len_j = aligner.score(sequences[j], sequences[j])
            identity = (2 * score) / (len_i + len_j) if (len_i + len_j) > 0 else 0.0
            matrix[i, j] = max(0.0, min(1.0, identity))
            matrix[j, i] = matrix[i, j]

    return matrix


def plot_comparison(
    seq_id: np.ndarray,
    cosine: np.ndarray,
    labels: list[str],
    out: Path,
) -> None:
    n = len(labels)
    xs, ys, names_i, names_j = [], [], [], []

    for i in range(n):
        for j in range(i + 1, n):
            xs.append(seq_id[i, j])
            ys.append(cosine[i, j])
            names_i.append(labels[i].split("|")[0])
            names_j.append(labels[j].split("|")[0])

    xs = np.array(xs)
    ys = np.array(ys)

    # Find interesting pairs:
    # remote homologs: low seq_id (< 0.3), high cosine (> 0.75)
    # opposite: high seq_id (> 0.5), low cosine (< 0.5)
    remote_mask = (xs < 0.30) & (ys > 0.75)
    opposite_mask = (xs > 0.50) & (ys < 0.50)

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(xs, ys, c="#888888", s=30, alpha=0.6, label="all pairs")

    if remote_mask.any():
        ax.scatter(xs[remote_mask], ys[remote_mask], c="#d62728", s=60, edgecolors="black",
                   linewidth=0.5, label=f"remote homologs (seq_id<0.30, cosine>0.75): {remote_mask.sum()}")
        for k in np.where(remote_mask)[0]:
            ax.annotate(f"{names_i[k]}—{names_j[k]}", (xs[k], ys[k]),
                        fontsize=6, ha="center", va="bottom",
                        textcoords="offset points", xytext=(0, 4))

    if opposite_mask.any():
        ax.scatter(xs[opposite_mask], ys[opposite_mask], c="#1f77b4", s=60, edgecolors="black",
                   linewidth=0.5, marker="s",
                   label=f"high seq_id, low cosine (seq_id>0.50, cosine<0.50): {opposite_mask.sum()}")
        for k in np.where(opposite_mask)[0]:
            ax.annotate(f"{names_i[k]}—{names_j[k]}", (xs[k], ys[k]),
                        fontsize=6, ha="center", va="top",
                        textcoords="offset points", xytext=(0, -8))

    ax.set_xlabel("Global sequence identity")
    ax.set_ylabel("ESMC embedding cosine similarity")
    ax.set_title("Sequence identity vs. Embedding similarity")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.1, 1.05)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote: {out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare pairwise sequence identity with ESMC embedding cosine similarity."
    )
    parser.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    parser.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    parser.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    parser.add_argument("--out", type=Path, default=Path("seq_vs_emb.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = read_fasta(args.fasta)
    sequences = [seq for _, seq in entries]
    labels = args.labels.read_text().splitlines()

    print(f"computing pairwise sequence identity for {len(sequences)} proteins ...")
    seq_id = pairwise_sequence_identity(sequences)

    print("computing pairwise cosine similarity ...")
    matrix = np.load(args.embeddings).astype(np.float32)
    faiss.normalize_L2(matrix)
    cosine = matrix @ matrix.T

    n = len(labels)
    seq_id_flat = []
    cosine_flat = []
    for i in range(n):
        for j in range(i + 1, n):
            seq_id_flat.append(seq_id[i, j])
            cosine_flat.append(cosine[i, j])

    corr = np.corrcoef(seq_id_flat, cosine_flat)[0, 1]

    # Find remote homolog candidates
    remote_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if seq_id[i, j] < 0.30 and cosine[i, j] > 0.75:
                remote_pairs.append((labels[i].split("|")[0], labels[j].split("|")[0], seq_id[i, j], cosine[i, j]))

    print(f"\nPearson r: {corr:.3f}")
    print(f"\nRemote homolog candidates (seq_id < 0.30, cosine > 0.75):")
    if remote_pairs:
        remote_pairs.sort(key=lambda x: -x[3])
        for a, b, sid, cos in remote_pairs:
            print(f"  {a} — {b}  seq_id={sid:.3f}  cosine={cos:.3f}")
    else:
        print("  (none)")

    plot_comparison(seq_id, cosine, labels, args.out)


if __name__ == "__main__":
    main()