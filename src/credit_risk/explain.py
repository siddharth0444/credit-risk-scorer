"""Explanations in business terms.

Both methods work on *groups* of raw inputs (e.g. all six monthly balances), because
the model's engineered features are built from several raw columns and a credit
officer thinks in concepts like "repayment history", not "BILL_AMT4".
"""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config


def grouped_permutation_importance(model, X: pd.DataFrame, y: pd.Series,
                                   groups: dict[str, list[str]] = config.FEATURE_GROUPS,
                                   n_repeats: int = 10, seed: int = config.SEED) -> pd.DataFrame:
    """Drop in ROC-AUC when a whole group of columns is shuffled together.

    Shuffling breaks the link between that information and the outcome. A large drop
    means the model relies on it. Columns within a group are shuffled with the same
    permutation so their relationship to each other is kept.
    """
    rng = np.random.default_rng(seed)
    base = roc_auc_score(y, model.predict_proba(X)[:, 1])
    rows = []
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            order = rng.permutation(len(X))
            shuffled[cols] = X[cols].to_numpy()[order]
            drops.append(base - roc_auc_score(y, model.predict_proba(shuffled)[:, 1]))
        rows.append({"group": name, "auc_drop": np.mean(drops), "auc_drop_std": np.std(drops)})
    return pd.DataFrame(rows).sort_values("auc_drop", ascending=False).reset_index(drop=True)


def reference_profile(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """A 'typical customer who paid': the median of each column among non-defaulters."""
    return X.loc[y == 0, config.BEHAVIOUR].median()


def reason_codes(model, customer: pd.DataFrame, reference: pd.Series,
                 groups: dict[str, list[str]] = config.FEATURE_GROUPS) -> pd.DataFrame:
    """How much each group of inputs moves this customer's risk away from typical.

    For each group, replace the customer's values with the reference profile and
    re-score. The change in probability is that group's contribution: positive means
    it raises the customer's risk. This is a simple, model-agnostic method. It can't
    capture every interaction, but it is easy to explain and to verify.
    """
    if len(customer) != 1:
        raise ValueError("Pass exactly one customer.")
    # Row 0 is the customer; row i + 1 has group i set to typical. One batch, one model call.
    batch = pd.concat([customer] * (len(groups) + 1), ignore_index=True).astype(float)
    for i, cols in enumerate(groups.values(), start=1):
        batch.loc[i, cols] = reference[cols].to_numpy(dtype=float)
    p, *p_typical = model.predict_proba(batch)[:, 1]
    out = pd.DataFrame({"factor": list(groups), "contribution": p - np.array(p_typical)})
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index) \
              .reset_index(drop=True).assign(probability=p)


def decisive_factor(reasons: pd.DataFrame, threshold: float) -> dict | None:
    """The factor that comes closest to changing the decision if it were typical.

    `reasons` comes from `reason_codes`, which already re-scored the customer with each
    factor set to typical. The result says which risk that leads to and whether it `changes`
    the decision. None means no factor moves the risk towards the line at all.
    """
    p = reasons["probability"].iloc[0]
    flagged = p >= threshold
    contribution = reasons["contribution"]
    row = reasons.loc[contribution.idxmax() if flagged else contribution.idxmin()]
    if row["contribution"] == 0 or (row["contribution"] > 0) != flagged:
        return None
    probability = float(p - row["contribution"])
    return {"factor": row["factor"], "probability": probability,
            "changes": bool((probability >= threshold) != flagged)}


def contributions(model, X: pd.DataFrame, reference: pd.Series,
                  groups: dict[str, list[str]] = config.FEATURE_GROUPS) -> pd.DataFrame:
    """Reason codes for many customers at once: one row per customer, one column per factor."""
    X = X.astype(float)
    p = model.predict_proba(X)[:, 1]
    return pd.DataFrame({name: p - model.predict_proba(X.assign(**reference[cols]))[:, 1]
                         for name, cols in groups.items()}, index=X.index)
