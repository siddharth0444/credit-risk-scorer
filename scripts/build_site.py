"""Build the always-on version of the app: a static site with the model inside.

    python scripts/build_site.py            # writes _site/
    python -m http.server -d _site 8000     # then open http://localhost:8000

The page reuses the two components of the Streamlit app. Everything it shows comes
from the committed model and result tables, exported here to one JSON file.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from credit_risk import config, evaluation, features, train

SITE = config.PROJECT_ROOT / "site"
APP = config.PROJECT_ROOT / "app"
HISTOGRAM_BINS = 45  # 2-point bins from 0% to 90%, as in the Streamlit app


def export_model(pipeline) -> dict:
    """The boosted trees as flat arrays. Leaves have feature -1."""
    booster = pipeline[-1]
    out = {"baseline": float(booster._baseline_prediction[0, 0]), "roots": [],
           "feature": [], "threshold": [], "left": [], "right": [], "value": []}
    for (tree,) in booster._predictors:
        nodes, start = tree.nodes, len(out["feature"])
        if nodes["is_categorical"].any():
            raise ValueError("Categorical splits are not supported by site/model.js.")
        leaf = nodes["is_leaf"].astype(bool)
        out["roots"].append(start)
        out["feature"] += np.where(leaf, -1, nodes["feature_idx"].astype(int)).tolist()
        out["threshold"] += np.where(leaf, 0, nodes["num_threshold"]).tolist()
        out["left"] += np.where(leaf, 0, nodes["left"].astype(int) + start).tolist()
        out["right"] += np.where(leaf, 0, nodes["right"].astype(int) + start).tolist()
        out["value"] += np.where(leaf, nodes["value"], 0).tolist()
    return out


def outcomes(y: pd.Series, p: pd.Series) -> list[list[float]]:
    curve = evaluation.cost_curve(y, p)
    return curve[["threshold", "tp", "fp", "fn"]].astype(object).to_numpy().tolist()


def fairness() -> list[dict]:
    rows = []
    for name in ["Sex", "Age", "Education", "Marital status"]:
        table = pd.read_csv(config.TABLES_DIR / f"fairness_{name.lower().replace(' ', '_')}.csv")
        rows += [{"group": f"Age {r.group}" if name == "Age" else r.group,
                  "customers": int(r.customers), "caught": r.recall,
                  "alarms": r.false_positive_rate} for r in table.itertuples()]
    return rows


def export_data() -> dict:
    meta = train.load_metadata()
    preds = pd.read_csv(config.TABLES_DIR / "predictions.csv")
    examples = pd.read_csv(config.TABLES_DIR / "example_customers.csv")
    intervals = pd.read_csv(config.TABLES_DIR / "test_intervals.csv", index_col="result")
    oof, test = (preds[preds["split"] == s] for s in ("train_oof", "test"))
    y, p = test[config.TARGET], test["probability"]
    assert features.feature_names()[: len(config.BEHAVIOUR)] == config.BEHAVIOUR
    return {
        "model": export_model(train.load_model()),
        "reference": [meta["reference_profile"][c] for c in config.BEHAVIOUR],
        "groups": [{"name": name, "columns": [config.BEHAVIOUR.index(c) for c in cols]}
                   for name, cols in config.FEATURE_GROUPS.items()],
        "bands": config.RISK_BANDS,
        "months": config.MONTHS,
        "statuses": [[code, label] for code, label in config.STATUS_LABELS.items()],
        "costs": {"missed": config.COST_MISSED_DEFAULT, "alarm": config.COST_FALSE_ALARM},
        "examples": [{"id": int(r["ID"]), "values": [int(r[c]) for c in config.BEHAVIOUR]}
                     for _, r in examples.iterrows()],
        "outcomes": {"train": outcomes(oof[config.TARGET], oof["probability"]),
                     "test": outcomes(y, p), "train_size": len(oof), "test_size": len(test)},
        "people": [[round(float(a), 5), int(b)] for a, b in zip(p, y, strict=True)],
        "histogram": np.histogram(p, HISTOGRAM_BINS, (0, 0.9))[0].tolist(),
        "calibration": evaluation.calibration_table(y, p).round(4).to_dict("records"),
        "models": [{"name": k, "auc": v["roc_auc"]} for k, v in meta["cv_scores"].items()],
        "test_auc": meta["test_scores"]["Gradient boosting (tuned)"]["roc_auc"],
        "ranges": intervals[["low", "high"]].T.to_dict("list"),
        "fairness": fairness(),
    }


def build(out: Path) -> Path:
    """Write the complete site to `out`, replacing files from an earlier build."""
    out.mkdir(parents=True, exist_ok=True)
    page = (SITE / "index.html").read_text("utf-8")
    for name in ["scorecard", "crowd"]:
        folder = APP / "components" / name
        html, css = ((folder / f"{name}.{ext}").read_text("utf-8") for ext in ("html", "css"))
        marker = f"<!-- component: {name} -->"
        if marker not in page:
            raise ValueError(f"site/index.html has no place for the {name} component.")
        # A declarative shadow root: styled and visible before any script runs.
        page = page.replace(marker, f'<template shadowrootmode="open"><style>{css}</style>'
                                    f"{html}</template>")
        shutil.copy(folder / f"{name}.js", out / f"{name}.js")
    (out / "index.html").write_text(page, "utf-8")
    for file in SITE.iterdir():
        if file.name != "index.html" and not file.name.startswith("."):
            shutil.copy(file, out / file.name)
    shutil.copy(APP / "static" / "archivo-latin.woff2", out)
    shutil.copy(APP / "static" / "archivo-OFL.txt", out)
    (out / "data.json").write_text(json.dumps(export_data(), separators=(",", ":")), "utf-8")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=config.PROJECT_ROOT / "_site")
    print(f"Site written to {build(parser.parse_args().out)}")
