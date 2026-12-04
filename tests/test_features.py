from pipeline.features import FEATURES, LEAKY, TYPE_COLUMNS, frame_from_request, prepare
from tests.conftest import synthetic_raw


def test_prepare_drops_trials_without_phase():
    raw = synthetic_raw(200)
    out = prepare(raw)
    assert len(out) == (raw["phase"] != "NA").sum()
    assert set(out["phase"]) <= {"PHASE1", "PHASE2", "PHASE3"}


def test_leaky_columns_never_used_as_features():
    for col in LEAKY + ["duration_months", "why_stopped", "overall_status", "label"]:
        assert col not in FEATURES


def test_label_is_completed():
    out = prepare(synthetic_raw(200))
    assert ((out["overall_status"] == "COMPLETED") == (out["label"] == 1)).all()


def test_intervention_types_are_multi_hot():
    raw = synthetic_raw(50)
    raw.loc[:, "intervention_types"] = "DRUG|OTHER"
    out = prepare(raw)
    assert (out["type_drug"] == 1).all() and (out["type_other"] == 1).all() and (out["type_device"] == 0).all()


def test_booleans_keep_unknown_distinct():
    raw = synthetic_raw(30)
    raw["has_dmc"] = [True, False, None] * 10
    raw["phase"] = "PHASE2"
    assert set(prepare(raw)["has_dmc"]) == {"yes", "no", "unknown"}


def test_request_frame_matches_training_columns():
    row = frame_from_request({"phase": "PHASE2", "intervention_types": ["DEVICE"], "has_dmc": None})
    assert list(row.columns) == FEATURES + ["conditions", "brief_summary"]
    assert row.loc[0, "type_device"] == 1 and row[TYPE_COLUMNS].sum(axis=1)[0] == 1
    assert row.loc[0, "has_dmc"] == "unknown"
