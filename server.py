import time
from pathlib import Path

import faiss
import numpy as np
import torch
import uvicorn
from esm.pretrained import ESMC_300M_202412
from esm.sdk.api import ESMProtein, LogitsConfig
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

EMBEDDINGS_PATH = Path("embeddings.npy")
LABELS_PATH = Path("labels.txt")

app = FastAPI()

model = None
device = None
index: faiss.IndexFlatIP
labels: list[str]


@app.on_event("startup")
def startup() -> None:
    global model, device, index, labels

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"loading model on {device} ...")
    model = ESMC_300M_202412(device=device, use_flash_attn=False)

    matrix = np.load(EMBEDDINGS_PATH).astype(np.float32)
    labels = LABELS_PATH.read_text().splitlines()
    faiss.normalize_L2(matrix)
    index = faiss.IndexFlatIP(matrix.shape[1])
    index.add(matrix)
    print(f"ready: {len(labels)} proteins indexed, dim={matrix.shape[1]}")


def embed_sequence(sequence: str) -> np.ndarray:
    with torch.inference_mode():
        protein = ESMProtein(sequence=sequence)
        t = model.encode(protein)
        output = model.logits(t, LogitsConfig(return_embeddings=True))
        residue = output.embeddings[:, 1 : len(sequence) + 1, :]
        mean_embedding = residue.mean(dim=1).squeeze(0).detach().cpu().numpy()
    return mean_embedding.astype(np.float32)


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return HTML_TEMPLATE


@app.post("/search")
async def search(request: Request) -> dict:
    body = await request.json()
    sequence = body.get("sequence", "").strip().upper()
    k = min(body.get("k", 5), len(labels))

    if not sequence:
        return {"error": "No sequence provided"}

    started = time.time()
    query_vec = embed_sequence(sequence)
    query_vec = query_vec.reshape(1, -1)
    faiss.normalize_L2(query_vec)
    distances, indices = index.search(query_vec, k)

    results = []
    for dist, idx in zip(distances[0].tolist(), indices[0].tolist()):
        results.append({
            "rank": len(results) + 1,
            "index": idx,
            "label": labels[idx],
            "cosine": round(dist, 4),
        })

    return {
        "sequence_length": len(sequence),
        "elapsed_ms": round((time.time() - started) * 1000),
        "results": results,
    }


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ESMC Protein Search</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
         max-width: 800px; margin: 40px auto; padding: 0 20px; color: #1a1a1a; }
  h1 { font-size: 1.5rem; margin-bottom: 8px; }
  .sub { color: #666; font-size: 0.9rem; margin-bottom: 24px; }
  textarea { width: 100%; height: 100px; padding: 12px; font-family: monospace; font-size: 0.85rem;
             border: 1px solid #ccc; border-radius: 6px; resize: vertical; }
  button { margin-top: 8px; padding: 8px 20px; font-size: 0.95rem; cursor: pointer;
           background: #1a1a1a; color: #fff; border: none; border-radius: 6px; }
  button:hover { background: #333; }
  .result { margin-top: 24px; }
  .result h2 { font-size: 1.1rem; margin-bottom: 12px; }
  table { width: 100%; border-collapse: collapse; }
  th, td { padding: 8px 12px; text-align: left; border-bottom: 1px solid #eee; font-size: 0.9rem; }
  th { color: #666; font-weight: 600; }
  .cosine { font-family: monospace; }
  .info { color: #888; font-size: 0.8rem; margin-bottom: 12px; }
  .error { color: #d32f2f; }
  #spinner { display: none; margin-left: 8px; }
</style>
</head>
<body>
<h1>ESMC Protein Semantic Search</h1>
<p class="sub">Paste an amino acid sequence to find similar proteins in the dataset.</p>
<form id="searchForm">
  <textarea id="sequence" placeholder="Amino acid sequence, e.g. MSKGEELFTGVVPILVELDGDVNGHK..."></textarea>
  <br>
  <button type="submit">Search</button>
</form>
<div id="result" class="result"></div>
<script>
  document.getElementById('searchForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    const seq = document.getElementById('sequence').value.trim();
    if (!seq) return;

    const resultDiv = document.getElementById('result');
    resultDiv.innerHTML = '<p class="info">Searching...</p>';

    try {
      const resp = await fetch('/search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sequence: seq, k: 5 })
      });
      const data = await resp.json();

      if (data.error) {
        resultDiv.innerHTML = `<p class="error">${data.error}</p>`;
        return;
      }

      let html = `<h2>Results</h2>
        <p class="info">Sequence length: ${data.sequence_length} &middot; ${data.elapsed_ms} ms</p>
        <table><tr><th>#</th><th>Protein</th><th>Cosine</th></tr>`;
      for (const r of data.results) {
        const parts = r.label.split('|');
        html += `<tr>
          <td>${r.rank}</td>
          <td><strong>${parts[0]}</strong> ${parts[1] || ''} <span style="color:#888">${parts[2] || ''}</span></td>
          <td class="cosine">${r.cosine}</td>
        </tr>`;
      }
      html += '</table>';
      resultDiv.innerHTML = html;
    } catch (err) {
      resultDiv.innerHTML = `<p class="error">Error: ${err.message}</p>`;
    }
  });
</script>
</body>
</html>"""


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765)