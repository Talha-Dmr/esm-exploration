# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Local environment for [ESMC](https://github.com/evolutionaryscale/esm) (EvolutionaryScale Model C), a 300M-parameter protein language model. Two main capabilities:

1. **Embeddings** (dim=960) — mean residue vectors for protein-level comparison
2. **Logits** — per-position amino acid probabilities for mutation effect scoring

## Unified CLI

All tools accessible via `cli.py`:

```bash
source .venv/bin/activate

# Embedding
.venv/bin/python cli.py embed --sequence MSKGEELFTGV...
.venv/bin/python cli.py batch dataset.fasta

# Search & visualization
.venv/bin/python cli.py search --query 1 --k 5
.venv/bin/python cli.py visualize
.venv/bin/python cli.py compare

# Mutation scoring (logits-based, NOT embeddings)
.venv/bin/python cli.py mutate --demo
.venv/bin/python cli.py validate

# Analysis
.venv/bin/python cli.py domain --protein SRC_HUMAN
.venv/bin/python cli.py interpolate --a HBA_HUMAN --b HBB_HUMAN
.venv/bin/python cli.py attention --protein HBB_HUMAN --layer 29
.venv/bin/python cli.py probe

# Server
.venv/bin/python cli.py serve
```

Legacy standalone scripts (`embed.py`, `search.py`, etc.) still work.

Package manager is `uv`. Install: `uv pip install esm faiss-cpu umap-learn fastapi uvicorn biopython` (esm==3.2.3).

## Architecture

### Embedding pipeline (protein-level)

`embed.py` → single sequence → (960,) vector.
`embed_batch.py` → FASTA → (N, 960) matrix + labels.txt.

Flow: `ESMProtein(sequence)` → `model.encode()` → `model.logits(LogitsConfig(return_embeddings=True))` → `output.embeddings[:, 1:len(seq)+1, :].mean(dim=1)` → `.npy`.

Key SDK types: `esm.pretrained.ESMC_300M_202412`, `esm.sdk.api.ESMProtein`, `esm.sdk.api.LogitsConfig`.

### Logits pipeline (position-level)

`mutation_score.py` → `MutationScorer` class. Uses `LogitsConfig(sequence=True)` to get per-position logits over 64-token vocab (20 standard AAs at tokens 4–23). Mutation score = `log P(alt_aa | pos) - log P(ref_aa | pos)`.

`validate_clinvar.py` fetches ClinVar variants via myvariant.info API, scores them, plots pathogenic vs benign distributions. Achieved AUC=0.985 on TP53.

### Hidden states

`probe_layers.py` uses `LogitsConfig(return_hidden_states=True)` → tensor (30 layers, batch, L+2, 960). Layer probing shows representations crystallize very late: correlation with final layer is near-zero until layer ~27, then jumps to 1.0 at layer 29.

### Attention maps

`attention_map.py` uses a forward hook on `blocks[layer].attn` to capture layer input, recomputes Q/K, and extracts attention probabilities. ESMC does not expose attention weights via its public API.

### Generalized model flow

```
ESMProtein → model.encode() → EncodedProtein
                                  ├── .sequence (token IDs, start/end padded)
                                  └── .coordinates (None for sequence-only)
EncodedProtein → model.logits(LogitsConfig(...)) → ForwardTrackData
                                  ├── .logits.sequence (if sequence=True)
                                  ├── .embeddings (if return_embeddings=True)
                                  └── .hidden_states (if return_hidden_states=True)
```

Model weights auto-download from HuggingFace Hub to `~/.cache/huggingface`.

## Hardware constraints

- GPU: NVIDIA GeForce RTX 2070 (8 GB VRAM)
- ESMC 300M fits comfortably when GPU is free; fails with CUDA OOM if ~6.4 GB already used
- ESMFold2 (6B) not practical locally — cloud GPU needed
- Only one ESMC model instance at a time; GPU memory is not shared

## File inventory

| File | Purpose |
|------|---------|
| `cli.py` | Unified CLI for all tools |
| `embed.py` | Single-sequence embedding |
| `embed_batch.py` | Batch FASTA embedding |
| `search.py` | FAISS cosine similarity search |
| `visualize.py` | UMAP 2D projection |
| `compare.py` | Sequence identity vs embedding similarity (Pearson r=-0.012) |
| `mutation_score.py` | Logits-based mutation effect scoring |
| `validate_clinvar.py` | ClinVar validation (AUC=0.985 on TP53) |
| `domain_scan.py` | Sliding-window domain boundary detection |
| `interpolate.py` | Embedding-space interpolation between two proteins |
| `attention_map.py` | Hook-based attention map extraction |
| `probe_layers.py` | Hidden state probing across transformer layers |
| `server.py` | FastAPI semantic search server (port 8765) |
| `dataset.fasta` | 23 proteins across 13 functional categories |
| `embeddings.npy` | Pre-computed (23, 960) embedding matrix |
| `labels.txt` | Protein headers for embeddings.npy |

## Key findings

- **Embedding similarity is orthogonal to sequence identity** (Pearson r=-0.012). ESMC captures functional relationships invisible to BLAST.
- **Logits-based mutation scoring achieves AUC=0.985** on TP53 ClinVar variants. Pathogenic mutations have strongly negative log_odds (-10.5 mean); benign variants are near zero (-1.9 mean).
- **Sickle cell E6V scores positively** (log_odds=+1.19) — the model learned that valine is common at this position across evolution. Species-agnostic training limits human-specific pathogenicity detection.
- **Layer representations crystallize at the very end.** Early/mid layers have near-zero correlation with the final embedding. The last 2–3 layers do the heavy lifting for functional clustering.
- **Linear interpolation in embedding space does not reveal intermediate proteins.** The embedding manifold has compact, well-separated clusters.