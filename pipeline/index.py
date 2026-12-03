"""
Build the similar-trial search index: sentence embeddings of each brief summary in FAISS.

Run from the project root after ingest:  python -m pipeline.index
Writes artifacts/trials.faiss and artifacts/trials_meta.parquet (row i of the
metadata is vector i of the index).
"""
from __future__ import annotations

from pathlib import Path

# faiss before torch: avoids the duplicate-OpenMP crash on macOS.
import faiss  # noqa: I001
import pandas as pd
from sentence_transformers import SentenceTransformer

from .features import prepare

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EMB_MODEL = "all-MiniLM-L6-v2"
META_COLUMNS = ["nct_id", "phase", "overall_status", "label", "start_year", "why_stopped", "conditions"]


def main():
    df = prepare(pd.read_parquet(ROOT / "data" / "trials_raw.parquet"))
    df = df.dropna(subset=["brief_summary"]).reset_index(drop=True)
    print(f"Embedding {len(df):,} trial summaries with {EMB_MODEL}…")
    emb = SentenceTransformer(EMB_MODEL).encode(
        df["brief_summary"].tolist(), batch_size=64, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    index = faiss.IndexFlatIP(emb.shape[1])  # inner product on unit vectors = cosine
    index.add(emb)
    ARTIFACTS.mkdir(exist_ok=True)
    faiss.write_index(index, str(ARTIFACTS / "trials.faiss"))
    df[META_COLUMNS].to_parquet(ARTIFACTS / "trials_meta.parquet", index=False)
    print(f"Indexed {index.ntotal:,} trials.")


if __name__ == "__main__":
    main()
