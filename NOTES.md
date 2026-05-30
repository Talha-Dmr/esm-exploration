# ESM / ESMC exploration notes

Date: 2026-05-28

## Context

We started from the Biohub/EvolutionaryScale announcement for:

- ESMC
- ESMFold2
- ESM Atlas

The phrase "world model of protein biology" was the main point of interest. We interpreted it as a learned representation of protein sequence space that can support several downstream tasks:

- sequence embeddings
- semantic protein search
- function prediction
- mutation/variant effect exploration
- structure prediction
- protein design workflows

## Local machine

Current local hardware observed during setup:

- GPU: NVIDIA GeForce RTX 2070
- VRAM: about 8GB
- RAM: about 16GB
- Disk was tight but usable, with roughly 34-40GB free during the setup.

## Environment setup

Working directory:

```bash
/home/talha/projects/esm
```

Created a Python 3.12 virtual environment:

```bash
uv venv --python /usr/bin/python3.12 .venv
```

Installed ESM:

```bash
uv pip install esm
```

Verified package/runtime:

- `esm==3.2.3`
- `torch==2.12.0+cu130`
- CUDA available
- RTX 2070 detected by PyTorch

Approximate storage after setup:

- `.venv`: about 5.3GB
- `~/.cache/huggingface`: about 8.2GB
- `~/.cache/uv`: about 2.0GB

## ESMC result

We successfully ran `ESMC_300M_202412` on GPU.

Sample sequence length:

```text
79 amino acids
```

Observed output:

```text
token_embeddings_shape: (1, 81, 960)
residue_embeddings_shape: (1, 79, 960)
mean_embedding_shape: (960,)
mean_embedding_first5: [-0.006392, -0.005867, 0.003311, 0.003312, 0.011233]
elapsed_sec: about 1.7s after cache warmup
```

The extra 2 tokens in `(1, 81, 960)` come from model sequence boundary/special tokens. For downstream work we slice out the residue embeddings:

```python
residue_embeddings = output.embeddings[:, 1 : len(sequence) + 1, :]
mean_embedding = residue_embeddings.mean(dim=1)
```

## Files created

- `embed.py`: CLI script for generating an ESMC mean residue embedding.
- `README.md`: short setup and usage instructions.
- `embedding.npy`: first test embedding output, shape `(960,)`.

Run the default smoke test:

```bash
cd /home/talha/projects/esm
.venv/bin/python embed.py
```

Run with a direct sequence:

```bash
.venv/bin/python embed.py --sequence MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGK
```

Run with FASTA:

```bash
.venv/bin/python embed.py --fasta protein.fasta --out protein.embedding.npy
```

## GPU notes

When another project was using about 6.4GB VRAM, ESMC 300M failed with CUDA OOM. With the GPU free, the ESMC 300M test ran successfully.

Conclusion:

- ESMC 300M is practical on this machine.
- Avoid running it at the same time as other heavy GPU jobs.

## ESMFold2 assessment

ESMFold2 is probably not practical locally on this RTX 2070.

Reasons:

- Official examples load it separately via Transformers, not through the currently installed `esm==3.2.3` local API.
- The installed package did not contain:

```text
esm.models.esmfold2
transformers.models.esmfold2
```

- The announcement/README path indicates ESMFold2 is based on ESMC 6B.
- A 6B model likely needs far more than 8GB VRAM, especially with structure/diffusion components.

Practical conclusion:

- Use this PC for ESMC embeddings/search/classification.
- Use cloud GPU for ESMFold2 if we want to test structure prediction seriously.

## Good next project

The most sensible next step is a small protein semantic search system:

1. Collect a small FASTA set, around 20-100 proteins.
2. Generate ESMC mean embeddings with `embed.py`.
3. Store embeddings in a simple NumPy matrix first.
4. Add nearest-neighbor search with FAISS or scikit-learn.
5. Later turn it into a small FastAPI/React app or notebook.

This keeps us close to the "world model" idea: proteins become vectors in a learned biological representation space, and we can search/cluster them by model-learned similarity rather than exact sequence matching.

## Follow-up work added later

Additional experiments were added after the initial smoke test:

- `dataset.fasta`: small mixed protein dataset.
- `embed_batch.py`: batch ESMC embedding generation.
- `search.py`: FAISS cosine search over protein embeddings.
- `visualize.py`: UMAP visualization.
- `server.py`: minimal FastAPI web UI for semantic protein search.
- `compare.py`: global sequence identity vs ESMC embedding cosine similarity.
- `mutation_score.py`: position-wise mutation scoring with ESMC logits.
- `validate_clinvar.py`: rough ClinVar validation experiment for mutation scores.
- `domain_scan.py`: sliding-window residue embedding scan for possible domain boundaries.
- `interpolate.py`: linear interpolation between protein embeddings and nearest real proteins.
- `attention_map.py`: hook-based attention extraction for one ESMC transformer layer.

Generated outputs:

- `embeddings.npy`, `labels.txt`
- `umap.png`
- `seq_vs_emb.png`
- `clinvar_validation.png`
- `domain_boundaries.png`
- `interpolation.png`
- `attention_map.png`, `attention_map.npy`

Important caveats:

- `domain_scan.py` prints `cosine_drop`, but the value is actually adjacent-window cosine similarity. Lower values are the dips.
- `validate_clinvar.py` is exploratory. The gene/variant grouping logic is rough and should not be treated as a rigorous biological benchmark.
- `attention_map.py` does not use a public ESMC attention API. It captures a layer input and recomputes attention from Q/K for analysis.
- The dataset is intentionally small, so visual clusters and validation metrics are qualitative demos, not strong scientific claims.

The latest attention test ran successfully on GPU:

```text
protein: HBB_HUMAN (147 aa)
layer: 29
attention_shape: (147, 147)
output: attention_map.png, attention_map.npy
```
