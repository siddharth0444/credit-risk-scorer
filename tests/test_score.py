"""Scoring a file gives the same answers as scoring one customer at a time."""

import pandas as pd
import pytest

from credit_risk import config, explain, score, train

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present")
EXAMPLES = config.TABLES_DIR / "example_customers.csv"


def test_scores_and_reasons_match_the_single_customer_path(tmp_path):
    score.main([str(EXAMPLES), "--out", str(tmp_path / "out.csv")])
    scored = pd.read_csv(tmp_path / "out.csv", keep_default_na=False)
    examples = pd.read_csv(EXAMPLES)
    meta, model = train.load_metadata(), train.load_model()
    reference = pd.Series(meta["reference_profile"])
    assert scored["ID"].tolist() == examples["ID"].tolist()
    assert scored["probability"].tolist() == pytest.approx(examples["probability"].tolist())
    assert (scored["flagged"] == (scored["probability"] >= meta["decision"]["threshold"])).all()
    for i, reason in enumerate(scored["main_reason"]):
        codes = explain.reason_codes(model, examples.loc[[i], config.BEHAVIOUR], reference)
        raising = codes[codes["contribution"] > 0].sort_values("contribution", ascending=False)
        assert reason == (raising["factor"].iloc[0] if len(raising) else "")


def test_dearer_misses_flag_more_customers():
    assert score.choose_threshold(20, 1) < score.choose_threshold(5, 1)


@pytest.mark.parametrize("change, message", [
    (lambda df: df.drop(columns="PAY_1"), "Missing columns"),
    (lambda df: df.assign(PAY_1=99), "repayment status"),
    (lambda df: df.assign(LIMIT_BAL="lots"), "not numbers"),
    (lambda df: df.head(0), "No customers"),
])
def test_bad_files_are_refused_with_a_clear_message(tmp_path, capsys, change, message):
    path = tmp_path / "in.csv"
    change(pd.read_csv(EXAMPLES)).to_csv(path, index=False)
    with pytest.raises(SystemExit):
        score.main([str(path), "--out", str(tmp_path / "out.csv")])
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out.csv").exists()
