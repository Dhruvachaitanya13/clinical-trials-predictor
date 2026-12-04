"""
Build the similar-trial search index: sentence embeddings of each brief summary in FAISS.

Run from the project root after ingest:  python -m pipeline.index
Writes artifacts/trials.faiss and artifacts/trials_meta.parquet (row i of the
metadata is vector i of the index).
"""
from __future__ import annotations

# ruff: noqa: I001  (import order below is deliberate)

import os
from pathlib import Path

# torch (via sentence_transformers) must load before faiss: in the other order the two
# OpenMP runtimes clash and encoding segfaults on macOS.
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pandas as pd

from .features import prepare

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EMB_MODEL = "all-MiniLM-L6-v2"
CHUNK = 5000
META_COLUMNS = ["nct_id", "phase", "overall_status", "label", "start_year", "why_stopped", "conditions"]


def _free_gpu_cache():
    import torch

    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    df = prepare(pd.read_parquet(ROOT / "data" / "trials_raw.parquet"))
    df = df.dropna(subset=["brief_summary"]).reset_index(drop=True)
    print(f"Embedding {len(df):,} trial summaries with {EMB_MODEL}…", flush=True)
    # CPU by default: reliable everywhere. Set EMBED_DEVICE=mps or cuda to use a GPU.
    model = SentenceTransformer(EMB_MODEL, device=os.environ.get("EMBED_DEVICE", "cpu"))
    texts = df["brief_summary"].tolist()
    chunks = []
    # Encode in chunks and free cached GPU memory between them: on Apple Silicon the
    # MPS allocator otherwise keeps growing until it runs out of memory.
    for start in range(0, len(texts), CHUNK):
        chunks.append(model.encode(texts[start:start + CHUNK], batch_size=64,
                                   convert_to_numpy=True, normalize_embeddings=True))
        _free_gpu_cache()
        print(f"  {min(start + CHUNK, len(texts)):,}/{len(texts):,}", flush=True)
    emb = np.vstack(chunks).astype("float32")
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine
    index.add(emb)
    ARTIFACTS.mkdir(exist_ok=True)
    faiss.write_index(index, str(ARTIFACTS / "trials.faiss"))
    df[META_COLUMNS].to_parquet(ARTIFACTS / "trials_meta.parquet", index=False)
    print(f"Indexed {index.ntotal:,} trials.")


if __name__ == "__main__":
    main()
