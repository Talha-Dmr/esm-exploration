#!/usr/bin/env python3
"""ESMC CLI — unified interface for all protein embedding and analysis tools.

Usage:
  python cli.py embed --sequence MSKGE...
  python cli.py batch dataset.fasta
  python cli.py search --query 0
  python cli.py visualize
  python cli.py compare
  python cli.py mutate --demo
  python cli.py validate
  python cli.py domain --protein SRC_HUMAN
  python cli.py interpolate --a HBA_HUMAN --b HBB_HUMAN
  python cli.py attention --protein HBB_HUMAN
  python cli.py probe
  python cli.py serve
"""

import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).parent


def _run_module(module_name: str, extra_args: list[str]) -> None:
    """Run an existing script by module name, passing extra CLI args."""
    sys.argv = [str(PROJECT_DIR / f"{module_name}.py")] + extra_args

    if module_name == "embed":
        from embed import main
    elif module_name == "embed_batch":
        from embed_batch import main
    elif module_name == "search":
        from search import main
    elif module_name == "visualize":
        from visualize import main
    elif module_name == "compare":
        from compare import main
    elif module_name == "mutation_score":
        from mutation_score import main
    elif module_name == "validate_clinvar":
        from validate_clinvar import run_validation
        run_validation()
        return
    elif module_name == "domain_scan":
        from domain_scan import main
    elif module_name == "interpolate":
        from interpolate import main
    elif module_name == "attention_map":
        from attention_map import main
    elif module_name == "probe_layers":
        from probe_layers import main
    else:
        raise SystemExit(f"Unknown module: {module_name}")

    main()


def cmd_embed(args: argparse.Namespace) -> None:
    argv = []
    if args.sequence:
        argv.extend(["--sequence", args.sequence])
    if args.fasta:
        argv.extend(["--fasta", str(args.fasta)])
    if args.out:
        argv.extend(["--out", str(args.out)])
    if args.cpu:
        argv.append("--cpu")
    _run_module("embed", argv)


def cmd_batch(args: argparse.Namespace) -> None:
    argv = [str(args.fasta)]
    if args.out:
        argv.extend(["--out", str(args.out)])
    if args.labels:
        argv.extend(["--labels", str(args.labels)])
    if args.cpu:
        argv.append("--cpu")
    _run_module("embed_batch", argv)


def cmd_search(args: argparse.Namespace) -> None:
    argv = [str(args.embeddings), str(args.labels)]
    if args.query is not None:
        argv.extend(["--query", str(args.query)])
    if args.k:
        argv.extend(["--k", str(args.k)])
    if args.all:
        argv.append("--all")
    _run_module("search", argv)


def cmd_visualize(args: argparse.Namespace) -> None:
    argv = [str(args.embeddings), str(args.labels)]
    if args.out:
        argv.extend(["--out", str(args.out)])
    if args.seed is not None:
        argv.extend(["--seed", str(args.seed)])
    _run_module("visualize", argv)


def cmd_compare(args: argparse.Namespace) -> None:
    argv = [str(args.fasta), str(args.embeddings), str(args.labels)]
    if args.out:
        argv.extend(["--out", str(args.out)])
    _run_module("compare", argv)


def cmd_mutate(args: argparse.Namespace) -> None:
    argv = []
    if args.demo:
        argv.append("--demo")
    elif args.sequence:
        argv.extend(["--sequence", args.sequence])
        if args.position:
            argv.extend(["--position", str(args.position)])
        if args.heatmap:
            argv.extend(["--heatmap", str(args.heatmap)])
    else:
        argv.append("--demo")
    if args.cpu:
        argv.append("--cpu")
    _run_module("mutation_score", argv)


def cmd_validate(args: argparse.Namespace) -> None:
    _run_module("validate_clinvar", [])


def cmd_domain(args: argparse.Namespace) -> None:
    argv = [str(args.fasta)]
    if args.protein:
        argv.extend(["--protein", args.protein])
    if args.window:
        argv.extend(["--window", str(args.window)])
    if args.cpu:
        argv.append("--cpu")
    if args.out:
        argv.extend(["--out", str(args.out)])
    _run_module("domain_scan", argv)


def cmd_interpolate(args: argparse.Namespace) -> None:
    argv = [str(args.fasta)]
    argv.extend(["--a", args.a])
    argv.extend(["--b", args.b])
    if args.steps:
        argv.extend(["--steps", str(args.steps)])
    if args.cpu:
        argv.append("--cpu")
    if args.out:
        argv.extend(["--out", str(args.out)])
    _run_module("interpolate", argv)


def cmd_attention(args: argparse.Namespace) -> None:
    argv = [str(args.fasta)]
    if args.protein:
        argv.extend(["--protein", args.protein])
    if args.layer is not None:
        argv.extend(["--layer", str(args.layer)])
    if args.head is not None:
        argv.extend(["--head", str(args.head)])
    if args.cpu:
        argv.append("--cpu")
    if args.out:
        argv.extend(["--out", str(args.out)])
    _run_module("attention_map", argv)


def cmd_probe(args: argparse.Namespace) -> None:
    argv = [str(args.fasta)]
    if args.max_proteins:
        argv.extend(["--max-proteins", str(args.max_proteins)])
    if args.cpu:
        argv.append("--cpu")
    _run_module("probe_layers", argv)


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn
    from server import app
    uvicorn.run(app, host=args.host, port=args.port)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ESMC CLI — protein embedding and analysis tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", help="Available commands")

    # embed
    p = sub.add_parser("embed", help="Generate a single mean residue embedding")
    p.add_argument("--sequence", help="Amino acid sequence")
    p.add_argument("--fasta", type=Path, help="FASTA file (uses first sequence)")
    p.add_argument("--out", type=Path, default=Path("embedding.npy"))
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_embed)

    # batch
    p = sub.add_parser("batch", help="Batch-embed all sequences in a FASTA")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("--out", type=Path)
    p.add_argument("--labels", type=Path)
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_batch)

    # search
    p = sub.add_parser("search", help="FAISS similarity search over embeddings")
    p.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    p.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    p.add_argument("--query", type=int, help="Index of query protein")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--all", action="store_true", help="Print full pairwise matrix")
    p.set_defaults(func=cmd_search)

    # visualize
    p = sub.add_parser("visualize", aliases=["vis"], help="UMAP 2D projection plot")
    p.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    p.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    p.add_argument("--out", type=Path, default=Path("umap.png"))
    p.add_argument("--seed", type=int)
    p.set_defaults(func=cmd_visualize)

    # compare
    p = sub.add_parser("compare", aliases=["cmp"], help="Sequence identity vs embedding similarity")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("embeddings", type=Path, default=Path("embeddings.npy"), nargs="?")
    p.add_argument("labels", type=Path, default=Path("labels.txt"), nargs="?")
    p.add_argument("--out", type=Path, default=Path("seq_vs_emb.png"))
    p.set_defaults(func=cmd_compare)

    # mutate
    p = sub.add_parser("mutate", help="Score mutations with ESMC logits")
    p.add_argument("--sequence", help="Protein sequence")
    p.add_argument("--position", type=int, help="Position to scan (1-indexed)")
    p.add_argument("--heatmap", type=str, help="Scan all positions, save to .npy")
    p.add_argument("--demo", action="store_true", help="Run p53+HBB ClinVar demo")
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_mutate)

    # validate
    p = sub.add_parser("validate", help="Validate mutation scorer against ClinVar")
    p.set_defaults(func=cmd_validate)

    # domain
    p = sub.add_parser("domain", help="Sliding-window domain boundary scan")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("--protein", default="SRC_HUMAN")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=Path, default=Path("domain_boundaries.png"))
    p.set_defaults(func=cmd_domain)

    # interpolate
    p = sub.add_parser("interpolate", aliases=["interp"], help="Interpolate between two protein embeddings")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("--a", default="HBA_HUMAN")
    p.add_argument("--b", default="HBB_HUMAN")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=Path, default=Path("interpolation.png"))
    p.set_defaults(func=cmd_interpolate)

    # attention
    p = sub.add_parser("attention", aliases=["attn"], help="Extract attention map from ESMC layer")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("--protein", default="HBB_HUMAN")
    p.add_argument("--layer", type=int, default=29)
    p.add_argument("--head", type=int, help="Specific head (default: mean over heads)")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=Path, default=Path("attention_map.png"))
    p.set_defaults(func=cmd_attention)

    # probe
    p = sub.add_parser("probe", help="Hidden state probing across layers")
    p.add_argument("fasta", type=Path, default=Path("dataset.fasta"), nargs="?")
    p.add_argument("--max-proteins", type=int, default=20, dest="max_proteins")
    p.add_argument("--cpu", action="store_true")
    p.set_defaults(func=cmd_probe)

    # serve
    p = sub.add_parser("serve", help="Start FastAPI search server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        return

    args.func(args)


if __name__ == "__main__":
    main()