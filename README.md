# Clinical Trial Outcome Predictor

Estimates the probability that an interventional clinical trial will **complete** rather than be terminated, withdrawn or suspended. It also explains the estimate and retrieves the most similar historical trials with their real outcomes.

It uses only information available **when a trial is registered**, so it can be used before a trial starts.

## Results

Data: 159,100 interventional trials with a phase and a resolved status, from the public ClinicalTrials.gov API.
The split is by **start year**:

| Split | Start years | Trials |
|---|---|---|
| Train | 2000–2014 | 87,511 |
| Calibration | 2015–2016 | 14,697 |
| Test | 2017–2019 | 20,831 |

Test results, from `artifacts/metrics.json`:

| Model | ROC-AUC | PR-AUC (not completed) | Brier | Not-completed rate in top-10% risk |
|---|---|---|---|---|
| Logistic regression (structured) | 0.630 | 0.302 | 0.168 | 33.1% |
| XGBoost (structured) | 0.635 | 0.302 | 0.171 | 32.1% |
| TF-IDF logistic (conditions + summary text) | 0.669 | 0.335 | 0.170 | 37.3% |
| **Final: blend, isotonic-calibrated** | **0.675** | **0.333** | **0.165** | **37.9%** |

The base rate of not completing is 22.5%. Among the 10% of trials the model ranks as riskiest, 37.9% failed to complete, a 1.7× lift.

### Why the earlier 0.855 AUC was not real

The first version used `enrollment` and `duration_months`. Both are recorded **after** the outcome:

- Enrollment is the *actual* count once a trial ends. Withdrawn trials report 0; terminated trials have a median of 16.5, against 60 for completed ones.
- Duration comes from the completion or termination date.

Adding actual enrollment back on the same split gives **AUC 0.853**, which reproduces the old number. That is the leak, not skill. Both features are now excluded, along with `why_stopped`. A random split (also used before) gives 0.690 against 0.635 for the time-based split, so it flatters the model as well.

Both ablations are recorded in `metrics.json` on every training run.

## How it works

```
pipeline/ingest.py    ClinicalTrials.gov API v2 -> data/trials_raw.parquet (no account needed)
pipeline/features.py  registration-time features, shared by training and the API
pipeline/train.py     XGBoost + TF-IDF text model, blend weight and isotonic calibration
                      chosen on 2015-16, report on 2017-19, ablations -> artifacts/
pipeline/index.py     MiniLM sentence embeddings of every summary -> FAISS index
src/api.py            FastAPI service
dashboard/            Streamlit landscape dashboard
```

**Features**: phase, sponsor class, allocation, intervention model, masking, primary purpose, sex, number of arms, conditions and interventions, start year, intervention types (multi-hot), DMC, FDA-regulated, healthy volunteers. The text model adds condition names and the brief summary.

## API

```bash
uvicorn src.api:app        # http://localhost:8000/docs
```

- `POST /analyze` returns:
  - a calibrated completion probability and a risk band;
  - the **top factors**: XGBoost's exact SHAP contributions, summed back to each input field;
  - the **words** in the description that moved the text model most;
  - the k most similar past trials, with outcome, reason for stopping and a ClinicalTrials.gov link.
- `GET /model` returns the model version and the test metrics.
- `GET /ready` reports whether the model and index are loaded.

```bash
curl -X POST localhost:8000/analyze -H 'content-type: application/json' -d '{
  "description": "Randomized, double-blind, placebo-controlled phase 3 study of an oral GLP-1 receptor agonist in adults with type 2 diabetes",
  "phase": "PHASE3", "sponsor_class": "INDUSTRY", "conditions": ["Type 2 Diabetes"], "has_dmc": true }'
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m pipeline.ingest     # ~310k trials, a few minutes
python -m pipeline.train      # ~5 min on a laptop
python -m pipeline.index      # embeddings; ~20 min on CPU, faster on GPU / Apple Silicon
uvicorn src.api:app
streamlit run dashboard/streamlit_app.py
```

Docker (artifacts are mounted, not baked in):

```bash
docker build -t trials-api .
docker run -p 8000:8000 -v "$PWD/artifacts:/app/artifacts:ro" trials-api
```

## Tests and CI

`pytest` runs 19 tests on a synthetic dataset: features, leakage guard, API contract, validation and explanations. They need no downloads.

CI does the following:
- runs ruff and the tests;
- ingests 3,000 live trials as a smoke test of the API client;
- builds the Docker image and checks that it starts and reports not-ready without artifacts.

## Limitations

- "Completed" is not "succeeded": a completed trial can still miss its endpoint.
- Registry fields can be edited after registration, so some residual leakage is possible.
- Trials starting after 2019 are excluded from evaluation, because the ones already resolved are biased towards early stops.
- AUC around 0.68 means this is a screening signal, not a decision tool.

The notebooks in `notebooks/` are the original exploratory work, based on the AACT database.
