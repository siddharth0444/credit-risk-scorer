"""Score a file of customers with the trained model.

    python -m credit_risk.score customers.csv --out scored.csv

The input needs the 19 columns in config.BEHAVIOUR; any others are ignored. The output has
one row per customer: probability, risk band, the decision, and the factor that raises the
risk most. Change --cost-missed and --cost-alarm to move the decision line.
"""

import argparse
from pathlib import Path

import pandas as pd

from . import config, data, evaluation, explain, train


def score(customers: pd.DataFrame, model, reference: pd.Series, threshold: float) -> pd.DataFrame:
    """Probability, band, decision and main reason for every customer."""
    data.validate_inputs(customers)
    X = customers[config.BEHAVIOUR]
    probability = model.predict_proba(X)[:, 1]
    raised = explain.contributions(model, X, reference)
    out = pd.DataFrame({
        "probability": probability,
        "band": [evaluation.risk_band(p) for p in probability],
        "flagged": probability >= threshold,
        # Blank when nothing raises the risk above a typical customer's.
        "main_reason": raised.idxmax(axis=1).where(raised.max(axis=1) > 0, ""),
    }, index=customers.index)
    if config.ID in customers:
        out.insert(0, config.ID, customers[config.ID])
    return out


def choose_threshold(cost_missed: float, cost_alarm: float) -> float:
    """The cheapest line for these costs, from the saved out-of-fold training predictions."""
    preds = pd.read_csv(config.TABLES_DIR / "predictions.csv")
    oof = preds[preds["split"] == "train_oof"]
    return evaluation.best_threshold(oof[config.TARGET], oof["probability"],
                                     cost_missed=cost_missed, cost_false_alarm=cost_alarm)


def positive(text: str) -> float:
    value = float(text)
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number")
    return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m credit_risk.score",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("customers", type=Path, help="CSV file with one row per customer")
    parser.add_argument("--out", type=Path, default=Path("scored.csv"))
    parser.add_argument("--cost-missed", type=positive, default=config.COST_MISSED_DEFAULT,
                        help="cost of missing a defaulter (default: %(default)s)")
    parser.add_argument("--cost-alarm", type=positive, default=config.COST_FALSE_ALARM,
                        help="cost of a false alarm (default: %(default)s)")
    args = parser.parse_args(argv)

    reference = pd.Series(train.load_metadata()["reference_profile"])
    threshold = choose_threshold(args.cost_missed, args.cost_alarm)
    try:
        scored = score(pd.read_csv(args.customers), train.load_model(), reference, threshold)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    scored.to_csv(args.out, index=False)
    print(f"Scored {len(scored):,} customers and flagged {scored['flagged'].sum():,} "
          f"(risk of {threshold:.0%} or more). Saved to {args.out}")


if __name__ == "__main__":
    main()
