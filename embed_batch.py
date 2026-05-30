import argparse
import time
from pathlib import Path

import numpy as np
import torch
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein, LogitsConfig


def read_fasta(path: Path) -> list[tuple[str, str]]:
    """Return list of (header, sequence) tuples from a FASTA file."""
    entries: list[tuple[str, str]] = []
    current_header = ""
    current_lines: list[str] = []

    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_lines:
                entries.append((current_header, "".join(current_lines).upper()))
            current_header = line[1:]
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        entries.append((current_header, "".join(current_lines).upper()))

    if not entries:
        raise ValueError(f"No sequences found in {path}")
    return entries


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch-generate ESMC mean residue embeddings for a FASTA file."
    )
    parser.add_argument("fasta", type=Path, help="Path to a FASTA file with one or more sequences.")
    parser.add_argument("--out", type=Path, default=Path("embeddings.npy"), help="Output .npy path for the (N,960) matrix.")
    parser.add_argument("--labels", type=Path, default=Path("labels.txt"), help="Output path for sequence headers, one per line.")
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of CUDA.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    entries = read_fasta(args.fasta)

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    started = time.time()

    print(f"sequences: {len(entries)}")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    model = ESMC_300M_202412(device=device, use_flash_attn=False)
    embeddings: list[np.ndarray] = []

    with torch.inference_mode():
        for i, (header, sequence) in enumerate(entries):
            protein = ESMProtein(sequence=sequence)
            tensor = model.encode(protein)
            output = model.logits(tensor, LogitsConfig(return_embeddings=True))
            residue_embeddings = output.embeddings[:, 1 : len(sequence) + 1, :]
            mean_embedding = residue_embeddings.mean(dim=1).squeeze(0).detach().cpu().numpy()
            embeddings.append(mean_embedding)
            print(f"  [{i + 1}/{len(entries)}] {header.split('|')[0]}  len={len(sequence)}  shape={mean_embedding.shape}")

    matrix = np.stack(embeddings, axis=0)
    np.save(args.out, matrix)
    args.labels.write_text("\n".join(h for h, _ in entries))

    print(f"matrix_shape: {matrix.shape}")
    print(f"wrote: {args.out}")
    print(f"wrote: {args.labels}")
    print(f"elapsed_sec: {round(time.time() - started, 2)}")


if __name__ == "__main__":
    main()