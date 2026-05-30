import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein, LogitsConfig

AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")


class MutationScorer:
    def __init__(self, device: str = "cuda"):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() and device == "cuda" else "cpu"
        )
        self.model = ESMC_300M_202412(device=self.device, use_flash_attn=False)
        self.tokenizer = self.model.tokenizer
        self._aa_to_token = {aa: self.tokenizer.encode(aa)[1] for aa in AA_LIST}
        self._log_probs: torch.Tensor | None = None
        self._current_sequence: str = ""

    def encode(self, sequence: str) -> None:
        """Encode a sequence and cache log probabilities for all positions."""
        self._current_sequence = sequence
        protein = ESMProtein(sequence=sequence)
        with torch.inference_mode():
            encoded = self.model.encode(protein)
            output = self.model.logits(encoded, LogitsConfig(sequence=True))
        logits = output.logits.sequence  # (1, L+2, 64)
        self._log_probs = F.log_softmax(logits, dim=-1)

    def score(self, position: int, ref: str, alt: str) -> dict:
        """Score a single amino acid substitution. Position is 1-indexed."""
        if self._log_probs is None:
            raise RuntimeError("Call encode() first")

        ref_token = self._aa_to_token[ref]
        alt_token = self._aa_to_token[alt]

        ref_lp = self._log_probs[0, position, ref_token].item()
        alt_lp = self._log_probs[0, position, alt_token].item()
        log_odds = alt_lp - ref_lp

        return {
            "position": position,
            "ref": ref,
            "alt": alt,
            "ref_log_prob": round(ref_lp, 4),
            "alt_log_prob": round(alt_lp, 4),
            "log_odds": round(log_odds, 4),
        }

    def scan_position(self, position: int, ref: str, top_k: int = 5) -> list[dict]:
        """Rank all 19 alternative amino acids at a position."""
        results = []
        for alt in AA_LIST:
            if alt == ref:
                continue
            results.append(self.score(position, ref, alt))
        results.sort(key=lambda r: -r["log_odds"])
        return results[:top_k]

    def scan_all(self, sequence: str) -> np.ndarray:
        """Compute log_odds for all 19 substitutions at all positions.
        Returns (L, 20) array where columns are in AA_LIST order.
        Values are log P(alt|pos) - log P(ref|pos).
        """
        self.encode(sequence)
        L = len(sequence)
        matrix = np.full((L, 20), np.nan, dtype=np.float32)

        for pos in range(1, L + 1):
            ref = sequence[pos - 1]
            ref_token = self._aa_to_token[ref]
            ref_lp = self._log_probs[0, pos, ref_token].item()
            for j, alt in enumerate(AA_LIST):
                alt_token = self._aa_to_token[alt]
                alt_lp = self._log_probs[0, pos, alt_token].item()
                matrix[pos - 1, j] = alt_lp - ref_lp

        return matrix

    def score_variants(self, sequence: str, variants: list[tuple[int, str, str, ...]]) -> list[dict]:
        """Score a list of (position, ref, alt, ...) variants. Extra fields (e.g. pathogenic flag) are ignored."""
        self.encode(sequence)
        results = []
        for v in variants:
            results.append(self.score(v[0], v[1], v[2]))
        return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score amino acid substitutions using ESMC logits."
    )
    parser.add_argument("--sequence", help="Protein sequence to analyze.")
    parser.add_argument("--position", type=int, help="Position to scan (1-indexed).")
    parser.add_argument("--cpu", action="store_true", help="Force CPU.")
    parser.add_argument("--demo", action="store_true", help="Run demo on p53 and HBB known variants.")
    parser.add_argument("--heatmap", type=str, help="Scan all positions, save log_odds heatmap .npy to PATH.")
    return parser.parse_args()


def run_demo() -> None:
    """Demo: score known ClinVar pathogenic vs benign variants on p53 and HBB."""

    TP53 = (
        "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDPGPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYQGSYGFRLGFLHSGTAKSVTCTYSPALNKMFCQLAKTCPVQLWVDSTPPPGTRVRAMAIYKQSQHMTEVVRRCPHHERCSDSDGLAPPQHLIRVEGNLRVEYLDDRNTFRHSVVVPYEPPEVGSDCTTIHYNYMCNSSCMGGMNRRPILTIITLEDSSGNLLGRNSFEVRVCACPGRDRRTEEENLRKKGEPHHELPPGSTKRALPNNTSSSPQPKKKPLDGEYFTLQIRGRERFEMFRELNEALELKDAQAGKEPGGSRAHSSHLKSKKGQSTSRHKKLMFKTEGPDSD"
    )
    HBB = (
        "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH"
    )

    # Known ClinVar variants: (position, ref, alt, expected_pathogenic)
    p53_variants = [
        (175, "R", "H", True),   # R175H — hotspot, pathogenic
        (248, "R", "W", True),   # R248W — hotspot, pathogenic
        (273, "R", "H", True),   # R273H — hotspot, pathogenic
        (273, "R", "C", True),   # R273C — hotspot, pathogenic
        (282, "R", "W", True),   # R282W — hotspot, pathogenic
        (245, "G", "S", True),   # G245S — pathogenic
        (249, "R", "S", True),   # R249S — pathogenic
        (72, "P", "R", False),   # P72R — benign polymorphism
        (47, "P", "S", False),   # P47S — benign
        (36, "P", "R", False),   # P36R — benign (note: actual sequence is proline)
    ]

    hbb_variants = [
        (6, "E", "V", True),     # E6V — sickle cell, pathogenic
        (6, "E", "K", True),     # E6K — HbC, pathogenic
        (7, "E", "K", True),     # E7K — Hb Siriraj, pathogenic
        (26, "E", "K", True),    # E26K — HbE, pathogenic
        (121, "E", "Q", True),   # E121Q — HbD Punjab, pathogenic
    ]

    print("=== ESMC Logits-Based Mutation Scoring ===\n")
    print("log_odds = log P(alt | position) - log P(ref | position)")
    print("More negative → mutation is more 'surprising' to the model → likely deleterious\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    print()

    scorer = MutationScorer(device)

    for name, sequence, variants in [("p53 (TP53)", TP53, p53_variants), ("Hemoglobin beta (HBB)", HBB, hbb_variants)]:
        print(f"--- {name} ---")
        started = time.time()
        results = scorer.score_variants(sequence, variants)
        elapsed = (time.time() - started) * 1000

        print(f"{'Pos':>4s} {'Mut':>8s} {'Patho':>6s} {'ref_logP':>9s} {'alt_logP':>9s} {'log_odds':>9s}")
        print("-" * 52)
        for r, v in zip(results, variants):
            pathogenic = v[3]
            print(
                f"{r['position']:4d} {v[1]+str(v[0])+v[2]:>8s} "
                f"{'YES' if pathogenic else 'no':>6s} "
                f"{r['ref_log_prob']:9.4f} {r['alt_log_prob']:9.4f} {r['log_odds']:9.4f}"
            )

        # Separate scores by expected pathogenicity
        patho_scores = [r["log_odds"] for r, v in zip(results, variants) if v[3]]
        benign_scores = [r["log_odds"] for r, v in zip(results, variants) if not v[3]]

        if patho_scores:
            print(f"  mean log_odds (pathogenic): {np.mean(patho_scores):.3f}")
        if benign_scores:
            print(f"  mean log_odds (benign):     {np.mean(benign_scores):.3f}")
        print(f"  elapsed: {elapsed:.0f} ms")
        print()


def main() -> None:
    args = parse_args()

    if args.demo or (not args.sequence and not args.heatmap):
        run_demo()
        return

    device = "cpu" if args.cpu else "cuda"
    scorer = MutationScorer(device)
    sequence = args.sequence

    if args.heatmap:
        matrix = scorer.scan_all(sequence)
        np.save(args.heatmap, matrix)
        print(f"wrote: {args.heatmap}  shape={matrix.shape}")
        # Print positions with most negative substitutions (most constrained)
        min_scores = np.nanmin(matrix, axis=1)
        most_constrained = np.argsort(min_scores)[:10]
        print("\n10 most constrained positions:")
        for pos_idx in most_constrained:
            pos = pos_idx + 1
            alt_idx = np.nanargmin(matrix[pos_idx])
            print(f"  {sequence[pos_idx]}{pos}{AA_LIST[alt_idx]}  log_odds={matrix[pos_idx, alt_idx]:.4f}")
        return

    if args.position:
        pos = args.position
        ref = sequence[pos - 1]
        print(f"Scanning position {pos} ({ref})...")
        scorer.encode(sequence)
        top = scorer.scan_position(pos, ref, top_k=5)
        for r in top:
            print(f"  {r['ref']}→{r['alt']}  log_odds={r['log_odds']:.4f}")
    else:
        print("Use --position to scan a position, --heatmap to scan all, or --demo.")


if __name__ == "__main__":
    main()