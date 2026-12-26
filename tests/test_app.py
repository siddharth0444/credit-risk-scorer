"""The Streamlit app starts, scores the example customers and reacts to its controls."""

import json

import pandas as pd
import pytest

from credit_risk import config

APP = config.PROJECT_ROOT / "app" / "streamlit_app.py"
pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(),
                                reason="trained model not present; run python -m credit_risk.train")


def run_app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(APP), default_timeout=60).run()


def shown(at, component: str) -> dict:
    """The numbers sent to one of the app's custom components."""
    assert not at.exception
    protos = [e.proto for e in at.get("bidi_component")]
    return json.loads(next(p.json for p in protos if p.component_name == component))


def test_every_example_customer_gets_its_saved_score():
    examples = pd.read_csv(config.TABLES_DIR / "example_customers.csv")
    at = run_app()
    picker = at.segmented_control(key="customer")
    for option, saved in zip(picker.options, examples.itertuples(), strict=True):
        at.segmented_control(key="customer").set_value(option).run()
        card = shown(at, "scorecard")
        assert card["customer"] == f"Customer {saved.ID}"
        assert card["probability"] == pytest.approx(saved.probability, abs=1e-6)
        assert f"{card['band']} risk" == saved.label
        assert card["flagged"] == (card["probability"] >= card["threshold"])


def test_changing_the_credit_limit_changes_the_score():
    at = run_app()
    before = shown(at, "scorecard")
    at.number_input[0].set_value(500_000).run()
    after = shown(at, "scorecard")
    assert after["limit"] == 500_000
    assert after["customer"] == f"{before['customer']}, edited"
    assert after["probability"] != before["probability"]


def test_the_default_policy_matches_the_published_results():
    meta = json.loads(config.METADATA_PATH.read_text())
    policy = shown(run_app(), "crowd")
    assert policy["threshold"] == meta["decision"]["threshold"]
    assert policy["recall"] == pytest.approx(meta["test_decision"]["recall"], abs=1e-3)
    assert len(policy["people"]) == meta["data"]["test_rows"]


def test_raising_cost_of_missed_default_lowers_the_line_everywhere():
    at = run_app()
    before = shown(at, "crowd")["threshold"]
    at.slider(key="cost_missed").set_value(20.0).run()
    assert shown(at, "crowd")["threshold"] < before
    assert shown(at, "scorecard")["threshold"] == shown(at, "crowd")["threshold"]


def test_the_evidence_shows_the_saved_ranges():
    auc = pd.read_csv(config.TABLES_DIR / "test_intervals.csv", index_col="result").loc["roc_auc"]
    at = run_app()
    assert any(f"{auc['low']:.3f} to {auc['high']:.3f}" in c.value for c in at.caption)
