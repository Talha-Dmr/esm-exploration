"""Extract an approximate ESMC attention map for one protein.

ESMC does not expose attention weights in its public logits API. This script
captures the input to one transformer attention layer, recomputes Q/K for that
layer, and plots the resulting scaled-dot-product attention over residues.
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein

from embed_batch import read_fasta


def find_sequence(fasta: Path, prefix: str) -> tuple[str, str]:
    for header, sequence in read_fasta(fasta):
        if header.startswith(prefix):
            return header.split("|")[0], sequence
    raise SystemExit(f"Protein '{prefix}' not found in {fasta}")


def attention_from_layer_input(attn_module, x: torch.Tensor, seq_id: torch.Tensor | None) -> torch.Tensor:
    """Return attention probabilities as (B, heads, L, L)."""
    qkv = attn_module.layernorm_qkv(x)
    query, key, _value = torch.chunk(qkv, 3, dim=-1)
    query = attn_module.q_ln(query).to(query.dtype)
    key = attn_module.k_ln(key).to(query.dtype)
    query, key = attn_module._apply_rotary(query, key)

    bsz, seqlen, _ = query.shape
    heads = attn_module.n_heads
    d_head = attn_module.d_head

    query = query.reshape(bsz, seqlen, heads, d_head).transpose(1, 2)
    key = key.reshape(bsz, seqlen, heads, d_head).transpose(1, 2)

    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_head)
    if seq_id is not None:
        mask = seq_id.unsqueeze(-1) == seq_id.unsqueeze(-2)
        scores = scores.masked_fill(~mask.unsqueeze(1), float("-inf"))

    return torch.softmax(scores.float(), dim=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot an ESMC residue-residue attention map.")
    parser.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    parser.add_argument("--protein", default="HBB_HUMAN", help="Protein label prefix to analyze.")
    parser.add_argument("--layer", type=int, default=29, help="0-indexed transformer layer, default last layer.")
    parser.add_argument("--head", type=int, help="Attention head to plot. Defaults to mean over heads.")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("attention_map.png"))
    parser.add_argument("--npy", type=Path, default=Path("attention_map.npy"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    name, sequence = find_sequence(args.fasta, args.protein)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    model = ESMC_300M_202412(device=device, use_flash_attn=False)
    blocks = model.transformer.blocks
    if not 0 <= args.layer < len(blocks):
        raise SystemExit(f"--layer must be between 0 and {len(blocks) - 1}")

    captured: dict[str, torch.Tensor | None] = {}

    def capture(_module, inputs) -> None:
        captured["x"] = inputs[0].detach()
        captured["seq_id"] = inputs[1].detach() if inputs[1] is not None else None

    handle = blocks[args.layer].attn.register_forward_pre_hook(capture)
    try:
        with torch.inference_mode():
            encoded = model.encode(ESMProtein(sequence=sequence))
            sequence_tokens = encoded.sequence.to(device).unsqueeze(0)
            model(sequence_tokens=sequence_tokens)
    finally:
        handle.remove()

    if "x" not in captured:
        raise RuntimeError("Failed to capture attention layer input")

    with torch.inference_mode():
        probs = attention_from_layer_input(
            blocks[args.layer].attn,
            captured["x"],
            captured["seq_id"],
        )

    if args.head is not None:
        if not 0 <= args.head < probs.shape[1]:
            raise SystemExit(f"--head must be between 0 and {probs.shape[1] - 1}")
        attn = probs[0, args.head]
        title_suffix = f"head {args.head}"
    else:
        attn = probs[0].mean(dim=0)
        title_suffix = "mean over heads"

    # Remove beginning/end special tokens. Result is (L_residue, L_residue).
    residue_attn = attn[1 : len(sequence) + 1, 1 : len(sequence) + 1].detach().cpu().numpy()
    np.save(args.npy, residue_attn.astype(np.float32))

    top_pairs = []
    for i in range(residue_attn.shape[0]):
        for j in range(residue_attn.shape[1]):
            if abs(i - j) < 6:
                continue
            top_pairs.append((float(residue_attn[i, j]), i + 1, j + 1))
    top_pairs.sort(reverse=True)

    print(f"protein: {name} ({len(sequence)} aa)")
    print(f"layer: {args.layer}")
    print(f"attention_shape: {residue_attn.shape}")
    print("top long-range attention pairs:")
    for score, i, j in top_pairs[:10]:
        print(f"  {sequence[i - 1]}{i} -> {sequence[j - 1]}{j}  attention={score:.5f}")

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(residue_attn, cmap="magma", origin="lower", aspect="auto")
    ax.set_title(f"ESMC attention: {name}, layer {args.layer}, {title_suffix}")
    ax.set_xlabel("Key residue position")
    ax.set_ylabel("Query residue position")
    fig.colorbar(im, ax=ax, label="attention probability")
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)

    print(f"wrote: {args.out}")
    print(f"wrote: {args.npy}")


if __name__ == "__main__":
    main()
