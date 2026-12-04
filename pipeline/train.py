"""
Train, calibrate and evaluate the completion model on a time-based split.

  train        trials starting 2000-2014
  calibration  trials starting 2015-2016 (isotonic calibration only)
  test         trials starting 2017-2019 (never seen until the final report)

Final model: a blend of XGBoost on structured registration fields and a TF-IDF
logistic regression on the conditions + summary text, then isotonic calibration.

Trials starting after 2019 are excluded: the ones already resolved are biased
towards early stops, which would flatter or distort the test.

Run from the project root:  python -m pipeline.train
Writes artifacts/model.joblib, artifacts/metrics.json and data/trials_features.csv.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .features import BOOLEAN, CATEGORICAL, FEATURES, LEAKY, NUMERIC, TYPE_COLUMNS, prepare, text_of

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "trials_raw.parquet"
ARTIFACTS = ROOT / "artifacts"
SEED = 42


def build(model: str, numeric: list[str]) -> Pipeline:
    cats = CATEGORICAL + BOOLEAN
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="UNKNOWN")),
            ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ]), cats),
        ("types", "passthrough", TYPE_COLUMNS),
    ])
    if model == "logit":
        clf = LogisticRegression(max_iter=2000)
    else:
        clf = xgb.XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, eval_metric="auc",
            random_state=SEED, n_jobs=-1,
        )
    return Pipeline([("pre", pre), ("clf", clf)])


def build_text() -> Pipeline:
    """TF-IDF over conditions + brief summary, logistic regression on top."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000,
                                  sublinear_tf=True, stop_words="english")),
        ("clf", LogisticRegression(C=0.5, max_iter=3000)),
    ])


def blend(w_text: float, p_text: np.ndarray, p_struct: np.ndarray) -> np.ndarray:
    return w_text * p_text + (1 - w_text) * p_struct


def scores(y: np.ndarray, p: np.ndarray) -> dict:
    """Metrics framed around the useful question: which trials are at risk of not completing?"""
    risk = 1 - p
    top = risk >= np.quantile(risk, 0.9)
    return {
        "roc_auc": round(roc_auc_score(y, p), 4),
        "pr_auc_not_completed": round(average_precision_score(1 - y, risk), 4),
        "brier": round(brier_score_loss(y, p), 4),
        "base_rate_not_completed": round(float(1 - y.mean()), 4),
        "not_completed_rate_in_top_decile_risk": round(float(1 - y[top].mean()), 4),
        "n": int(len(y)),
    }


def split(df: pd.DataFrame):
    year = df["start_year"]
    return (
        df[year.between(2000, 2014)],
        df[year.between(2015, 2016)],
        df[year.between(2017, 2019)],
    )


def main() -> dict:
    t0 = time.time()
    df = prepare(pd.read_parquet(RAW))
    train, calib, test = split(df)
    print(f"{len(df):,} trials with a phase; train {len(train):,} / calib {len(calib):,} / test {len(test):,}")
    X, y = (lambda d: d[FEATURES]), (lambda d: d["label"].to_numpy())

    logit = build("logit", NUMERIC).fit(X(train), y(train))
    model = build("xgb", NUMERIC).fit(X(train), y(train))
    text = build_text().fit(text_of(train), y(train))

    # Blend weight and calibration are both chosen on the calibration years only.
    pc_struct, pc_text = model.predict_proba(X(calib))[:, 1], text.predict_proba(text_of(calib))[:, 1]
    w_text = max((0.0, 0.3, 0.5, 0.7, 1.0), key=lambda w: roc_auc_score(y(calib), blend(w, pc_text, pc_struct)))
    calibrator = IsotonicRegression(out_of_bounds="clip").fit(blend(w_text, pc_text, pc_struct), y(calib))

    pt_struct, pt_text = model.predict_proba(X(test))[:, 1], text.predict_proba(text_of(test))[:, 1]
    results = {
        "logistic_regression": scores(y(test), logit.predict_proba(X(test))[:, 1]),
        "xgboost_structured": scores(y(test), pt_struct),
        "text_tfidf_logistic": scores(y(test), pt_text),
        "final_blend_calibrated": scores(y(test), calibrator.predict(blend(w_text, pt_text, pt_struct))),
    }

    # Ablation 1: what the leaky enrollment feature does on the same temporal split.
    leaky_cols = FEATURES + LEAKY
    leaky = build("xgb", NUMERIC + LEAKY).fit(train[leaky_cols], y(train))
    results["ablation_with_leaky_enrollment"] = scores(y(test), leaky.predict_proba(test[leaky_cols])[:, 1])

    # Ablation 2: a random split (what the original notebook did) vs the temporal one.
    pool = df[df["start_year"].between(2000, 2019)]
    tr, te = train_test_split(pool, test_size=0.2, stratify=pool["label"], random_state=SEED)
    rnd = build("xgb", NUMERIC).fit(X(tr), y(tr))
    results["ablation_random_split"] = scores(y(te), rnd.predict_proba(X(te))[:, 1])

    version = time.strftime("%Y-%m-%d")
    metrics = {
        "model_version": version,
        "data": "ClinicalTrials.gov API v2, interventional trials with a phase and a resolved status",
        "split": {"train": "start 2000-2014", "calibration": "start 2015-2016", "test": "start 2017-2019"},
        "sizes": {"all": len(df), "train": len(train), "calibration": len(calib), "test": len(test)},
        "features": FEATURES,
        "excluded_as_leaky": ["enrollment (actual)", "duration", "why_stopped"],
        "results": results,
        "train_seconds": round(time.time() - t0, 1),
    }
    ARTIFACTS.mkdir(exist_ok=True)
    metrics["blend_weight_text"] = w_text
    joblib.dump({"pipeline": model, "text": text, "w_text": w_text, "calibrator": calibrator,
                 "version": version, "features": FEATURES}, ARTIFACTS / "model.joblib")
    (ARTIFACTS / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # The dashboard reads this file.
    keep = ["nct_id", "overall_status", "label", "enrollment", "brief_summary", "why_stopped", "conditions"]
    df[list(dict.fromkeys(keep + FEATURES))].to_csv(ROOT / "data" / "trials_features.csv", index=False)

    print(json.dumps(results, indent=2))
    return metrics


if __name__ == "__main__":
    main()
