"""
Download resolved interventional trials from the public ClinicalTrials.gov API (v2).

No account or credentials needed. Writes data/trials_raw.parquet, one row per trial.
Run from the project root:  python -m pipeline.ingest  [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

API = "https://clinicaltrials.gov/api/v2/studies"
STATUSES = ("COMPLETED", "TERMINATED", "WITHDRAWN", "SUSPENDED")
FIELDS = [
    "NCTId", "Phase", "OverallStatus", "WhyStopped", "StartDate", "StudyFirstSubmitDate",
    "EnrollmentCount", "EnrollmentType", "LeadSponsorClass",
    "DesignAllocation", "DesignInterventionModel", "DesignMasking", "DesignPrimaryPurpose",
    "ArmGroupLabel", "Condition", "InterventionType", "BriefSummary", "OversightHasDMC",
    "HealthyVolunteers", "Sex", "IsFDARegulatedDrug", "IsFDARegulatedDevice",
]
OUT = Path(__file__).resolve().parents[1] / "data" / "trials_raw.parquet"


def _get(params: dict, retries: int = 5) -> dict:
    url = f"{API}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "clinical-trials-predictor/2.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


def flatten(study: dict) -> dict:
    p = study.get("protocolSection", {})
    ident, status = p.get("identificationModule", {}), p.get("statusModule", {})
    design = p.get("designModule", {})
    info = design.get("designInfo", {})
    enroll = design.get("enrollmentInfo", {})
    arms = p.get("armsInterventionsModule", {})
    elig = p.get("eligibilityModule", {})
    oversight = p.get("oversightModule", {})
    interventions = arms.get("interventions", [])
    return {
        "nct_id": ident.get("nctId"),
        "phase": "/".join(design.get("phases", [])) or None,
        "overall_status": status.get("overallStatus"),
        "why_stopped": status.get("whyStopped"),
        "start_date": status.get("startDateStruct", {}).get("date"),
        "first_submitted": status.get("studyFirstSubmitDate"),
        "enrollment": enroll.get("count"),
        "enrollment_type": enroll.get("type"),
        "sponsor_class": p.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class"),
        "allocation": info.get("allocation"),
        "intervention_model": info.get("interventionModel"),
        "masking": info.get("maskingInfo", {}).get("masking"),
        "primary_purpose": info.get("primaryPurpose"),
        "number_of_arms": len(arms.get("armGroups", [])) or None,
        "n_conditions": len(p.get("conditionsModule", {}).get("conditions", [])),
        "n_interventions": len(interventions),
        "intervention_types": "|".join(sorted({i.get("type", "") for i in interventions})),
        "conditions": "|".join(p.get("conditionsModule", {}).get("conditions", [])),
        "brief_summary": p.get("descriptionModule", {}).get("briefSummary"),
        "has_dmc": oversight.get("oversightHasDmc"),
        "fda_regulated": bool(oversight.get("isFdaRegulatedDrug") or oversight.get("isFdaRegulatedDevice")),
        "healthy_volunteers": elig.get("healthyVolunteers"),
        "sex": elig.get("sex"),
    }


def download(limit: int | None = None) -> pd.DataFrame:
    params = {
        "query.term": "AREA[StudyType]INTERVENTIONAL",
        "filter.overallStatus": ",".join(STATUSES),
        "fields": ",".join(FIELDS),
        "pageSize": 1000,
        "countTotal": "true",
    }
    rows, page = [], 0
    while True:
        data = _get(params)
        rows.extend(flatten(s) for s in data.get("studies", []))
        page += 1
        if page == 1:
            print(f"{data.get('totalCount'):,} trials to download")
        if page % 25 == 0:
            print(f"  {len(rows):,} downloaded")
        token = data.get("nextPageToken")
        if not token or (limit and len(rows) >= limit):
            break
        params["pageToken"] = token
    return pd.DataFrame(rows[:limit] if limit else rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="Stop after N trials (for quick tests)")
    args = ap.parse_args()
    df = download(args.limit)
    OUT.parent.mkdir(exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"Wrote {len(df):,} trials to {OUT}")
