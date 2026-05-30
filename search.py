import argparse
from pathlib import Path

import faiss
import numpy as np


def load_data(embeddings_path: Path, labels_path: Path) -> tuple[np.ndarray, list[str]]:
    matrix = np.load(embeddings_path).astype(np.float32)
    labels = labels_path.read_text().splitlines()
    return matrix, labels


def build_index(matrix: np.ndarray) -> faiss.IndexFlatIP:
    """Build a FAISS inner-product index on L2-normalized vectors (= cosine similarity)."""
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    return index


def search(index: faiss.IndexFlatIP, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    query = query.copy().reshape(1, -1).astype(np.float32)
    faiss.normalize_L2(query)
    distances, indices = index.search(query, k)
    return distances[0], indices[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="FAISS similarity search over ESMC protein embeddings.")
    parser.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    parser.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    parser.add_argument("--query", type=int, help="Index of a sequence in the dataset to use as query.")
    parser.add_argument("--k", type=int, default=5, help="Number of nearest neighbors (default: 5).")
    parser.add_argument("--all", action="store_true", help="Print pairwise cosine similarities for the full matrix.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    matrix, labels = load_data(args.embeddings, args.labels)

    normalized = matrix.copy()
    faiss.normalize_L2(normalized)

    if args.all:
        sim = normalized @ normalized.T
        np.set_printoptions(precision=3, linewidth=120)
        print("pairwise_cosine_similarity:\n")
        header = [l.split("|")[0] for l in labels]
        print(f"{'':>14s}  " + "  ".join(f"{h:>12s}" for h in header))
        print("-" * (16 + 15 * len(header)))
        for i, h in enumerate(header):
            row = "  ".join(f"{sim[i, j]:12.3f}" for j in range(len(header)))
            print(f"{h:>14s}  {row}")
        return

    if args.query is None:
        args.query = 0

    if not (0 <= args.query < len(labels)):
        raise SystemExit(f"Query index {args.query} out of range (0–{len(labels) - 1})")

    query_vec = matrix[args.query]
    distances, indices = search(build_index(matrix), query_vec, min(args.k + 1, len(labels)))

    print(f"query: [{args.query}] {labels[args.query]}\n")
    for rank, (dist, idx) in enumerate(zip(distances, indices)):
        marker = "  <--" if idx == args.query else ""
        print(f"  {rank}. [{idx}] {labels[idx]}  cosine={dist:.4f}{marker}")


if __name__ == "__main__":
    main()