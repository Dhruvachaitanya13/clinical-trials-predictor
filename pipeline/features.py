"""
Feature definitions shared by training and the API, so both see identical inputs.

Rule: a feature is allowed only if it is known when the trial is registered.
Excluded because they are recorded after the outcome (target leakage):
  * enrollment    - ACTUAL count once a trial ends; withdrawn trials report 0
  * duration      - derived from the completion / termination date
  * why_stopped   - only filled in for stopped trials
"""
from __future__ import annotations

import pandas as pd

NUMERIC = ["number_of_arms", "n_conditions", "n_interventions", "start_year"]
CATEGORICAL = [
    "phase", "sponsor_class", "allocation", "intervention_model",
    "masking", "primary_purpose", "sex",
]
BOOLEAN = ["has_dmc", "fda_regulated", "healthy_volunteers"]
INTERVENTION_TYPES = [
    "DRUG", "BIOLOGICAL", "DEVICE", "PROCEDURE", "BEHAVIORAL",
    "RADIATION", "DIETARY_SUPPLEMENT", "GENETIC", "COMBINATION_PRODUCT", "OTHER",
]
TYPE_COLUMNS = [f"type_{t.lower()}" for t in INTERVENTION_TYPES]
FEATURES = NUMERIC + CATEGORICAL + BOOLEAN + TYPE_COLUMNS

# Used only for the leakage ablation in the model card, never in the shipped model.
LEAKY = ["enrollment"]

PHASES = ("EARLY_PHASE1", "PHASE1", "PHASE1/PHASE2", "PHASE2", "PHASE2/PHASE3", "PHASE3", "PHASE4")


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Cleans raw API rows into the modelling frame (one row per trial, with label)."""
    df = raw[raw["phase"].isin(PHASES)].copy()
    df["start_year"] = pd.to_datetime(df["start_date"], errors="coerce", format="mixed").dt.year
    df["label"] = (df["overall_status"] == "COMPLETED").astype(int)
    types = df["intervention_types"].fillna("").str.split("|")
    for t, col in zip(INTERVENTION_TYPES, TYPE_COLUMNS):
        df[col] = types.apply(lambda ts, t=t: int(t in ts))
    for b in BOOLEAN:
        df[b] = _yes_no(df[b])
    return df.reset_index(drop=True)


def _yes_no(s: pd.Series) -> pd.Series:
    """Booleans become categories so "not reported" stays distinct from "no"."""
    return s.map({True: "yes", False: "no"}).fillna("unknown")


def text_of(df: pd.DataFrame) -> pd.Series:
    """The free text the text model reads: condition names, then the brief summary."""
    return df["conditions"].fillna("").str.replace("|", " ", regex=False) + " . " + df["brief_summary"].fillna("")


def frame_from_request(payload: dict) -> pd.DataFrame:
    """Turns one API request into a single-row frame with the model's columns."""
    row = {c: payload.get(c) for c in NUMERIC + CATEGORICAL}
    row.update({b: _yes_no(pd.Series([payload.get(b)]))[0] for b in BOOLEAN})
    types = {t.upper() for t in payload.get("intervention_types", [])}
    for t, col in zip(INTERVENTION_TYPES, TYPE_COLUMNS):
        row[col] = int(t in types)
    frame = pd.DataFrame([row], columns=FEATURES)
    frame["conditions"] = "|".join(payload.get("conditions") or [])
    frame["brief_summary"] = payload.get("description", "")
    return frame
