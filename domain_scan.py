"""Domain boundary detection via sliding-window ESMC embeddings.

Scans a multi-domain protein with a sliding window, embeds each window,
and plots cosine similarity between adjacent windows. Domain boundaries
appear as dips in similarity.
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


def embed_window(model, sequence: str, window: int, device) -> list[np.ndarray]:
    """Return mean embedding for each sliding window position."""
    embeddings = []
    protein = ESMProtein(sequence=sequence)

    with torch.inference_mode():
        encoded = model.encode(protein)
        output = model.logits(encoded, LogitsConfig(return_embeddings=True))
        residue_emb = output.embeddings[0, 1 : len(sequence) + 1, :]  # (L, 960)

    residue_np = residue_emb.detach().cpu().numpy()

    for i in range(len(sequence) - window + 1):
        window_emb = residue_np[i : i + window].mean(axis=0)
        embeddings.append(window_emb)

    return embeddings


def compute_similarity(embeddings: list[np.ndarray]) -> list[float]:
    """Cosine similarity between consecutive window embeddings."""
    matrix = np.stack(embeddings).astype(np.float32)
    faiss.normalize_L2(matrix)
    sims = []
    for i in range(len(matrix) - 1):
        sims.append(float(np.dot(matrix[i], matrix[i + 1])))
    return sims


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sliding-window domain boundary detection.")
    parser.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    parser.add_argument("--protein", default="SRC_HUMAN", help="Protein label prefix to scan.")
    parser.add_argument("--window", type=int, default=30, help="Sliding window size (default: 30).")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("domain_boundaries.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = read_fasta(args.fasta)
    sequence = None
    name = ""

    for header, seq in entries:
        if header.startswith(args.protein):
            name = header.split("|")[0]
            sequence = seq
            break

    if sequence is None:
        raise SystemExit(f"Protein '{args.protein}' not found in {args.fasta}")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")

    model = ESMC_300M_202412(device=device, use_flash_attn=False)
    print(f"protein: {name} ({len(sequence)} aa)")
    print(f"window: {args.window}")

    embeddings = embed_window(model, sequence, args.window, device)
    sims = compute_similarity(embeddings)
    windows = list(range(len(sims)))

    # Known domain boundaries for SRC (1-indexed → window-indexed)
    boundaries = {}
    if "SRC" in name:
        boundaries = {"SH3→SH2 (~145)": 145 - args.window // 2, "SH2→Kinase (~250)": 250 - args.window // 2}

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(windows, sims, linewidth=1.2, color="#1f77b4")
    ax.set_xlabel(f"Sliding window start position (window={args.window})")
    ax.set_ylabel("Cosine similarity with next window")
    ax.set_title(f"Domain boundary scan — {name}")

    for label, x in boundaries.items():
        if 0 < x < len(sims):
            ax.axvline(x=x, color="#d62728", linestyle="--", alpha=0.7)
            ax.annotate(label, (x, ax.get_ylim()[1] * 0.95), fontsize=8, color="#d62728",
                        ha="center", va="top", rotation=90)

    # Mark dips
    sims_arr = np.array(sims)
    local_min_mask = (sims_arr < np.roll(sims_arr, 1)) & (sims_arr < np.roll(sims_arr, -1))
    local_min_mask[0] = False
    local_min_mask[-1] = False
    dip_indices = np.where(local_min_mask & (sims_arr < np.percentile(sims_arr, 25)))[0]

    if len(dip_indices) > 0:
        ax.scatter(dip_indices, sims_arr[dip_indices], c="#d62728", s=40, zorder=5)
        for idx in dip_indices[:8]:
            ax.annotate(f"pos {idx + args.window // 2}", (idx, sims[idx]),
                        fontsize=7, ha="center", va="bottom",
                        textcoords="offset points", xytext=(0, 8))

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"\nTop dips (potential domain boundaries):")
    dip_data = [(i + args.window // 2, sims[i]) for i in dip_indices]
    dip_data.sort(key=lambda x: x[1])
    for pos, sim in dip_data[:6]:
        print(f"  position ~{pos}  cosine_drop={sim:.4f}")
    print(f"\nwrote: {args.out}")


if __name__ == "__main__":
    main()