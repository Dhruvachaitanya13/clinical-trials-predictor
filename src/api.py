"""
Clinical Trial Outcome Predictor API.

  GET  /         liveness
  GET  /ready    readiness: model and search index loaded?
  GET  /model    model version and held-out test metrics
  POST /analyze  calibrated completion probability, the factors behind it,
                 and the most similar historical trials with their real outcomes

Run from the project root:  uvicorn src.api:app
Artifacts are read from $ARTIFACTS_DIR (default: artifacts/), built by the pipeline.
"""
from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Literal, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, field_validator

from pipeline.features import BOOLEAN, CATEGORICAL, FEATURES, INTERVENTION_TYPES, PHASES, frame_from_request, text_of

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("trials-api")

ARTIFACTS_DIR = Path(os.environ.get("ARTIFACTS_DIR", "artifacts"))
STATE: dict = {}


def load_model(directory: Path) -> dict:
    bundle = joblib.load(directory / "model.joblib")
    metrics_path = directory / "metrics.json"
    bundle["metrics"] = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return bundle


def load_retrieval(directory: Path) -> dict:
    # torch (via sentence_transformers) before faiss; the reverse order segfaults on macOS.
    from sentence_transformers import SentenceTransformer  # noqa: I001
    import faiss

    return {
        "index": faiss.read_index(str(directory / "trials.faiss")),
        "meta": pd.read_parquet(directory / "trials_meta.parquet"),
        "embedder": SentenceTransformer("all-MiniLM-L6-v2"),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    for key, loader in (("model", load_model), ("retrieval", load_retrieval)):
        if key in STATE:  # already injected (tests)
            continue
        try:
            STATE[key] = loader(ARTIFACTS_DIR)
            logger.info("Loaded %s from %s", key, ARTIFACTS_DIR)
        except Exception as exc:  # keep serving; /ready reports what's missing
            logger.warning("Could not load %s: %s", key, exc)
    yield


app = FastAPI(
    title="Clinical Trial Outcome Predictor",
    description="Calibrated probability that a trial completes, why, and how similar past trials ended.",
    version="2.0.0",
    lifespan=lifespan,
)


class Trial(BaseModel):
    description: str = Field(..., min_length=20, max_length=5000, description="Brief summary of the trial.")
    phase: str = "PHASE2"
    number_of_arms: int = Field(2, ge=1, le=100)
    start_year: int = Field(2025, ge=1990, le=2035)
    n_conditions: int = Field(1, ge=0, le=100)
    n_interventions: int = Field(1, ge=0, le=100)
    sponsor_class: str = Field("INDUSTRY", examples=["INDUSTRY", "NIH", "OTHER_GOV", "OTHER"])
    allocation: Optional[str] = Field("RANDOMIZED", examples=["RANDOMIZED", "NON_RANDOMIZED"])
    intervention_model: Optional[str] = Field("PARALLEL", examples=["PARALLEL", "SINGLE_GROUP", "CROSSOVER"])
    masking: Optional[str] = Field("DOUBLE", examples=["NONE", "SINGLE", "DOUBLE", "TRIPLE", "QUADRUPLE"])
    primary_purpose: Optional[str] = Field("TREATMENT", examples=["TREATMENT", "PREVENTION", "DIAGNOSTIC"])
    sex: Optional[str] = Field("ALL", examples=["ALL", "FEMALE", "MALE"])
    has_dmc: Optional[bool] = None
    fda_regulated: Optional[bool] = None
    healthy_volunteers: Optional[bool] = None
    intervention_types: List[str] = Field(default_factory=lambda: ["DRUG"])
    conditions: List[str] = Field(default_factory=list, examples=[["Type 2 Diabetes"]])

    @field_validator("phase")
    @classmethod
    def phase_known(cls, v: str) -> str:
        if v.upper() not in PHASES:
            raise ValueError(f"phase must be one of {list(PHASES)}")
        return v.upper()

    @field_validator("sponsor_class", "allocation", "intervention_model", "masking", "primary_purpose", "sex")
    @classmethod
    def upper(cls, v):
        return v.upper() if isinstance(v, str) else v

    @field_validator("intervention_types")
    @classmethod
    def types_known(cls, v: List[str]) -> List[str]:
        bad = [t for t in v if t.upper() not in INTERVENTION_TYPES]
        if bad:
            raise ValueError(f"unknown intervention types {bad}; use {INTERVENTION_TYPES}")
        return [t.upper() for t in v]


class Factor(BaseModel):
    feature: str
    effect: Literal["raises", "lowers"]
    log_odds: float


class Term(BaseModel):
    term: str
    effect: Literal["raises", "lowers"]
    weight: float


class SimilarTrial(BaseModel):
    nct_id: str
    url: str
    phase: Optional[str]
    overall_status: str
    completed: bool
    why_stopped: Optional[str]
    similarity: float


class AnalyzeResponse(BaseModel):
    completion_probability: float
    risk: Literal["low", "medium", "high"]
    top_factors: List[Factor]
    top_terms: List[Term]
    historical_completion_rate_of_similar: Optional[float]
    similar_trials: List[SimilarTrial]
    model_version: str


def _risk_band(p_complete: float, base_not_completed: float) -> str:
    risk = 1 - p_complete
    if risk >= 2 * base_not_completed:
        return "high"
    if risk >= base_not_completed:
        return "medium"
    return "low"


def _top_factors(pipeline, X: pd.DataFrame, n: int = 4) -> List[Factor]:
    """Per-feature contributions (XGBoost's exact TreeSHAP), summed back to the input field."""
    pre, clf = pipeline.named_steps["pre"], pipeline.named_steps["clf"]
    contribs = clf.get_booster().predict(xgb.DMatrix(pre.transform(X)), pred_contribs=True)[0][:-1]
    fields = sorted(CATEGORICAL + BOOLEAN, key=len, reverse=True)
    totals: dict = {}
    for name, value in zip(pre.get_feature_names_out(), contribs):
        block, col = name.split("__", 1)
        if block == "cat":
            col = next(f for f in fields if col.startswith(f + "_"))
        totals[col] = totals.get(col, 0.0) + float(value)
    ranked = sorted(totals.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n]
    return [Factor(feature=k, effect="raises" if v > 0 else "lowers", log_odds=round(v, 3)) for k, v in ranked]


def _top_terms(text_pipeline, text: pd.Series, n: int = 3) -> List[Term]:
    """Words in the description that moved the text model most, each way."""
    tfidf, clf = text_pipeline.named_steps["tfidf"], text_pipeline.named_steps["clf"]
    row = tfidf.transform(text).tocsr()
    if row.nnz == 0:
        return []
    vocab = tfidf.get_feature_names_out()
    contrib = sorted(
        ((vocab[j], float(v * clf.coef_[0][j])) for j, v in zip(row.indices, row.data)),
        key=lambda kv: kv[1],
    )
    picked = [kv for kv in contrib[:n] if kv[1] < 0] + [kv for kv in contrib[::-1][:n] if kv[1] > 0]
    return [Term(term=t, effect="raises" if w > 0 else "lowers", weight=round(w, 3)) for t, w in picked]


@app.get("/")
def health():
    return {"status": "ok", "service": "clinical-trial-outcome-predictor", "version": app.version}


@app.get("/ready")
def ready():
    missing = [k for k in ("model", "retrieval") if k not in STATE]
    if missing:
        raise HTTPException(503, detail=f"Not ready, missing: {missing}")
    return {"status": "ready", "trials_indexed": STATE["retrieval"]["index"].ntotal,
            "model_version": STATE["model"]["version"]}


@app.get("/model")
def model_info():
    if "model" not in STATE:
        raise HTTPException(503, detail="Model not loaded.")
    return STATE["model"]["metrics"] or {"model_version": STATE["model"]["version"]}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(t: Trial, k: int = Query(5, ge=1, le=50)):
    bundle = STATE.get("model")
    if bundle is None:
        raise HTTPException(503, detail="Model not loaded.")

    frame = frame_from_request(t.model_dump())
    X, text = frame[FEATURES], text_of(frame)
    p_struct = float(bundle["pipeline"].predict_proba(X)[:, 1][0])
    p_text = float(bundle["text"].predict_proba(text)[:, 1][0])
    w = bundle["w_text"]
    prob = float(bundle["calibrator"].predict([w * p_text + (1 - w) * p_struct])[0])
    results = bundle["metrics"].get("results", {})
    base = results.get("final_blend_calibrated", {}).get("base_rate_not_completed", 0.2)

    similar: List[SimilarTrial] = []
    retrieval = STATE.get("retrieval")
    if retrieval:
        q = retrieval["embedder"].encode([t.description], normalize_embeddings=True)
        sims, idx = retrieval["index"].search(np.asarray(q, dtype="float32"), k)
        for sim, i in zip(sims[0], idx[0]):
            if i < 0:
                continue
            r = retrieval["meta"].iloc[int(i)]
            similar.append(SimilarTrial(
                nct_id=r["nct_id"], url=f"https://clinicaltrials.gov/study/{r['nct_id']}",
                phase=r.get("phase"), overall_status=r["overall_status"], completed=bool(r["label"]),
                why_stopped=r.get("why_stopped") if isinstance(r.get("why_stopped"), str) else None,
                similarity=round(float(sim), 3),
            ))

    return AnalyzeResponse(
        completion_probability=round(prob, 3),
        risk=_risk_band(prob, base),
        top_factors=_top_factors(bundle["pipeline"], X),
        top_terms=_top_terms(bundle["text"], text),
        historical_completion_rate_of_similar=(
            round(float(np.mean([s.completed for s in similar])), 3) if similar else None
        ),
        similar_trials=similar,
        model_version=bundle["version"],
    )
