"""Builds a small synthetic dataset and model so tests run without downloads or GPUs."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss  # noqa: E402  (before anything that may pull in torch)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402

from pipeline.features import FEATURES, prepare, text_of  # noqa: E402
from pipeline.train import build, build_text  # noqa: E402

rng = np.random.default_rng(0)


def synthetic_raw(n=600) -> pd.DataFrame:
    sponsor = rng.choice(["INDUSTRY", "NIH", "OTHER"], n)
    phase = rng.choice(["PHASE1", "PHASE2", "PHASE3", "NA"], n)
    # Industry trials complete more often, so the model has a signal to learn.
    p = np.where(sponsor == "INDUSTRY", 0.9, 0.6)
    status = np.where(rng.random(n) < p, "COMPLETED", rng.choice(["TERMINATED", "WITHDRAWN"], n))
    return pd.DataFrame({
        "nct_id": [f"NCT{i:08d}" for i in range(n)],
        "phase": phase,
        "overall_status": status,
        "why_stopped": np.where(status == "COMPLETED", None, "Slow accrual"),
        "start_date": [f"{y}-03" for y in rng.integers(2000, 2020, n)],
        "enrollment": rng.integers(0, 500, n),
        "sponsor_class": sponsor,
        "allocation": rng.choice(["RANDOMIZED", "NON_RANDOMIZED", None], n),
        "intervention_model": rng.choice(["PARALLEL", "SINGLE_GROUP"], n),
        "masking": rng.choice(["NONE", "DOUBLE"], n),
        "primary_purpose": rng.choice(["TREATMENT", "PREVENTION"], n),
        "number_of_arms": rng.integers(1, 4, n),
        "n_conditions": rng.integers(1, 3, n),
        "n_interventions": rng.integers(1, 3, n),
        "intervention_types": rng.choice(["DRUG", "DEVICE", "DRUG|OTHER", ""], n),
        "conditions": "Diabetes",
        "brief_summary": np.where(sponsor == "INDUSTRY", "sponsored multicenter efficacy study",
                                  "pilot feasibility study"),
        "has_dmc": rng.choice([True, False, None], n),
        "fda_regulated": rng.choice([True, False], n),
        "healthy_volunteers": rng.choice([True, False], n),
        "sex": "ALL",
    })


class FakeEmbedder:
    """Deterministic 8-d vectors instead of a 90 MB sentence-transformer."""

    def encode(self, texts, normalize_embeddings=True):
        v = np.ones((len(texts), 8), dtype="float32")
        return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture(scope="session")
def prepared():
    return prepare(synthetic_raw())


@pytest.fixture(scope="session")
def bundle(prepared):
    from pipeline.features import NUMERIC

    pipe = build("xgb", NUMERIC).fit(prepared[FEATURES], prepared["label"])
    cal = IsotonicRegression(out_of_bounds="clip").fit(pipe.predict_proba(prepared[FEATURES])[:, 1], prepared["label"])
    text = build_text().set_params(tfidf__min_df=1, tfidf__stop_words=None).fit(text_of(prepared), prepared["label"])
    return {"pipeline": pipe, "text": text, "w_text": 0.5, "calibrator": cal, "version": "test",
            "metrics": {"results": {"final_blend_calibrated": {"base_rate_not_completed": 0.25}}}}


@pytest.fixture(scope="session")
def retrieval(prepared):
    vecs = rng.normal(size=(len(prepared), 8)).astype("float32")
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    index = faiss.IndexFlatIP(8)
    index.add(vecs)
    return {"index": index, "meta": prepared, "embedder": FakeEmbedder()}
