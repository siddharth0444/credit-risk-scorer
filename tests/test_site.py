"""The static site gives the same answers as Python: the model, the reasons and the policy."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from credit_risk import config, evaluation, explain, train

sys.path.insert(0, str(config.PROJECT_ROOT / "scripts"))
import build_site  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="trained model not present"),
    # On CI a missing Node must fail loudly, not skip the check.
    pytest.mark.skipif(not shutil.which("node") and not os.environ.get("CI"),
                       reason="Node.js is not installed"),
]
COSTS = [(5.0, 1.0), (1.0, 5.0), (20.0, 0.5), (12.0, 1.0), (1.0, 1.0)]

SCRIPT = """
import { readFileSync } from "node:fs";
const [folder, input] = process.argv.slice(1);
const { decisiveFactor, predict, reasonCodes, riskBand, policy } = await import(`file://${folder}/model.mjs`);
const data = JSON.parse(readFileSync(`${folder}/data.json`));
const { customers, costs } = JSON.parse(readFileSync(input));
console.log(JSON.stringify({
  probabilities: customers.map((c) => predict(data.model, c)),
  reasons: customers.slice(0, 40).map((c) => reasonCodes(data, c).reasons),
  decisive: customers.slice(0, 40).map((c) => decisiveFactor(reasonCodes(data, c), 0.17)),
  bands: customers.map((c) => riskBand(data.bands, predict(data.model, c))),
  policies: costs.map(([missed, alarm]) => policy(data.outcomes, missed, alarm)),
}));
"""


def varied_customers(n: int = 3000) -> pd.DataFrame:
    """Random inputs that reach the corners: credit balances, zero bills, long delays."""
    rng = np.random.default_rng(config.SEED)
    frame = pd.DataFrame({"LIMIT_BAL": rng.integers(1, 101, n) * 10_000})
    for c in config.STATUS:
        frame[c] = rng.choice(list(config.STATUS_LABELS), n)
    for c in config.BILLS:
        frame[c] = np.where(rng.random(n) < 0.15, 0, rng.integers(-20_000, 400_000, n))
    for c in config.PAYMENTS:
        frame[c] = np.where(rng.random(n) < 0.25, 0, rng.integers(0, 60_000, n))
    examples = pd.read_csv(config.TABLES_DIR / "example_customers.csv")
    return pd.concat([examples, frame], ignore_index=True)[config.BEHAVIOUR]


@pytest.fixture(scope="module")
def browser(tmp_path_factory):
    folder = build_site.build(tmp_path_factory.mktemp("site"))
    shutil.copy(folder / "model.js", folder / "model.mjs")
    customers = varied_customers()
    (folder / "input.json").write_text(json.dumps({"customers": customers.to_numpy().tolist(),
                                                   "costs": COSTS}))
    run = subprocess.run(["node", "--input-type=module", "-e", SCRIPT, str(folder),
                          str(folder / "input.json")], capture_output=True, text=True, check=True)
    return customers, json.loads(run.stdout)


def test_probabilities_and_bands_match_python(browser):
    customers, js = browser
    expected = train.load_model().predict_proba(customers)[:, 1]
    np.testing.assert_allclose(js["probabilities"], expected, rtol=0, atol=1e-12)
    assert js["bands"] == [evaluation.risk_band(p) for p in expected]


def test_reasons_match_python(browser):
    customers, js = browser
    model = train.load_model()
    reference = pd.Series(train.load_metadata()["reference_profile"])[config.BEHAVIOUR]
    for i, reasons in enumerate(js["reasons"]):
        expected = explain.reason_codes(model, customers.iloc[[i]], reference)
        got = pd.DataFrame(reasons).set_index("factor")["contribution"]
        for row in expected.itertuples():
            assert got[row.factor] == pytest.approx(row.contribution, abs=1e-12)


def test_the_headline_number_is_the_real_one():
    meta = train.load_metadata()
    saving = 1 - (meta["test_decision"]["cost_per_customer"]
                  / min(meta["test_no_model_cost"].values()))
    page = " ".join((build_site.SITE / "index.html").read_text("utf-8").split())
    assert f"On {meta['data']['test_rows']:,} customers it had never seen, " \
           f"its decisions cost {saving:.0%} less" in page


def test_policy_matches_python(browser):
    preds = pd.read_csv(config.TABLES_DIR / "predictions.csv")
    oof, test = (preds[preds["split"] == s] for s in ("train_oof", "test"))
    for (missed, alarm), js in zip(COSTS, browser[1]["policies"], strict=True):
        costs = {"cost_missed": missed, "cost_false_alarm": alarm}
        threshold = evaluation.best_threshold(oof[config.TARGET], oof["probability"], **costs)
        expected = evaluation.decision_summary(test[config.TARGET], test["probability"],
                                               threshold, **costs)
        no_model = evaluation.no_model_cost(test[config.TARGET], **costs)
        assert js["threshold"] == threshold
        for key in ("recall", "flagged_rate", "precision"):
            assert js[key] == pytest.approx(expected[key])
        assert js["flag_nobody"] == pytest.approx(no_model["flag_nobody"])
        assert js["flag_everyone"] == pytest.approx(no_model["flag_everyone"])
        assert js["saving"] == pytest.approx(
            1 - expected["cost_per_customer"] / min(no_model.values()))


def test_decisive_factors_match_python(browser):
    customers, js = browser
    model = train.load_model()
    reference = pd.Series(train.load_metadata()["reference_profile"])[config.BEHAVIOUR]
    for i, got in enumerate(js["decisive"]):
        reasons = explain.reason_codes(model, customers.iloc[[i]], reference)
        expected = explain.decisive_factor(reasons, 0.17)
        assert (got is None) == (expected is None)
        if got:
            assert (got["factor"], got["changes"]) == (expected["factor"], expected["changes"])
            assert got["probability"] == pytest.approx(expected["probability"], abs=1e-12)
    # Both answers were tested.
    assert {got["changes"] for got in js["decisive"] if got} == {True, False}


SHARE_SCRIPT = """
import { readFileSync } from "node:fs";
const [folder] = process.argv.slice(1);
const { pack, unpack } = await import(`file://${folder}/share.mjs`);
const data = JSON.parse(readFileSync(`${folder}/data.json`));
const { id, values: original } = data.examples[1];
const edited = [...original];
edited[0] = 250000; edited[1] = 2; edited[7] = -1500;
const link = (values) => pack({ id, values, original, missed: 12.5, alarm: 0.5 });
const good = link(edited);
const swap = (i, v) => link(edited.map((old, j) => (j === i ? v : old)));
const bad = ["", "#", "#top", "#customer=0&costs=5,1", `#customer=${id}`,
  `#customer=${id}&costs=5`, `#customer=${id}&costs=,1`, `#customer=${id}&costs=99,1`,
  `${good},1`, good.replace("250000", "x"), swap(0, 0), swap(1, 9), swap(13, -1)];
console.log(JSON.stringify({ id, original, edited, plain: link(original),
  unedited: unpack(link(original), data), shared: unpack(good, data),
  refused: bad.map((hash) => unpack(hash, data)) }));
"""


def test_shared_links_bring_back_the_same_customer_and_refuse_bad_ones(tmp_path):
    folder = build_site.build(tmp_path)
    shutil.copy(folder / "share.js", folder / "share.mjs")
    run = subprocess.run(["node", "--input-type=module", "-e", SHARE_SCRIPT, str(folder)],
                         capture_output=True, text=True, check=True)
    js = json.loads(run.stdout)
    assert "history" not in js["plain"]  # an unedited customer keeps the link short
    for got, values in [(js["unedited"], js["original"]), (js["shared"], js["edited"])]:
        assert got["example"]["id"] == js["id"]
        assert got["values"] == values
        assert (got["missed"], got["alarm"]) == (12.5, 0.5)
    assert js["refused"] == [None] * len(js["refused"])
