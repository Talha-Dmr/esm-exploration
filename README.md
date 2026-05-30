# ESMC local smoke test

This directory is a small local setup for trying Biohub/EvolutionaryScale ESMC.

## Setup

The virtual environment is already created with Python 3.12:

```bash
source .venv/bin/activate
```

Installed package:

```bash
uv pip install esm
```

Verified locally:

- `esm==3.2.3`
- `torch==2.12.0+cu130`
- CUDA works on `NVIDIA GeForce RTX 2070`

## Run an embedding test

Use the built-in GFP-like sample sequence:

```bash
.venv/bin/python embed.py
```

Pass a sequence directly:

```bash
.venv/bin/python embed.py --sequence MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGK
```

Pass a FASTA file:

```bash
.venv/bin/python embed.py --fasta protein.fasta --out protein.embedding.npy
```

The script uses `ESMC_300M_202412` and writes a mean residue embedding with shape `(960,)`.

## Extra experiments

Batch embedding and search:

```bash
.venv/bin/python embed_batch.py dataset.fasta
.venv/bin/python search.py --query 1 --k 5
```

Domain boundary scan:

```bash
.venv/bin/python domain_scan.py --protein SRC_HUMAN
```

Embedding interpolation:

```bash
.venv/bin/python interpolate.py --a HBA_HUMAN --b HBB_HUMAN --steps 8
```

Attention map:

```bash
.venv/bin/python attention_map.py --protein HBB_HUMAN --layer 29
```
