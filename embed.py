import argparse
import time
from pathlib import Path

import numpy as np
import torch
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein, LogitsConfig


DEFAULT_SEQUENCE = (
    "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMK"
)


def read_fasta(path: Path) -> str:
    lines = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith(">"):
            continue
        lines.append(line)
    sequence = "".join(lines).upper()
    if not sequence:
        raise ValueError(f"No sequence found in {path}")
    return sequence


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an ESMC mean residue embedding.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sequence", help="Protein amino acid sequence.")
    source.add_argument("--fasta", type=Path, help="Path to a FASTA file.")
    parser.add_argument("--out", type=Path, default=Path("embedding.npy"))
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of CUDA.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequence = read_fasta(args.fasta) if args.fasta else args.sequence or DEFAULT_SEQUENCE

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    started = time.time()

    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")

    model = ESMC_300M_202412(device=device, use_flash_attn=False)
    protein = ESMProtein(sequence=sequence)

    with torch.inference_mode():
        tensor = model.encode(protein)
        output = model.logits(tensor, LogitsConfig(return_embeddings=True))
        residue_embeddings = output.embeddings[:, 1 : len(sequence) + 1, :]
        mean_embedding = residue_embeddings.mean(dim=1).squeeze(0).detach().cpu().numpy()

    np.save(args.out, mean_embedding)

    print(f"sequence_length: {len(sequence)}")
    print(f"token_embeddings_shape: {tuple(output.embeddings.shape)}")
    print(f"residue_embeddings_shape: {tuple(residue_embeddings.shape)}")
    print(f"mean_embedding_shape: {mean_embedding.shape}")
    print(f"mean_embedding_first5: {[round(float(x), 6) for x in mean_embedding[:5]]}")
    print(f"wrote: {args.out}")
    print(f"elapsed_sec: {round(time.time() - started, 2)}")


if __name__ == "__main__":
    main()

