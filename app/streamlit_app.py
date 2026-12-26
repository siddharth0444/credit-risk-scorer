"""Credit Risk Scorer: interactive demo.

Run locally:  streamlit run app/streamlit_app.py

The page reads top to bottom: score one customer, see the policy on 6,000 of them,
then the evidence for trusting the model. The two animated pieces live in
app/components; they receive finished numbers and only draw them.
"""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR.parent / "src"))

from credit_risk import config, evaluation, explain, train  # noqa: E402

GITHUB = "https://github.com/siddharth0444/credit-risk-scorer"
LINKEDIN = "https://www.linkedin.com/in/siddharthrajak"
UCI = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"
INK, INK_SOFT, GRID = "#0b1d26", "#4b5f68", "#e1e8e9"
RED, BLUE = "#dd4f36", "#1079b8"

STATUS_OPTIONS = list(config.STATUS_LABELS.values())
LABEL_TO_CODE = {v: k for k, v in config.STATUS_LABELS.items()}
HISTOGRAM_BINS = 45  # 2-point bins from 0% to 90%, the range of the test-set scores

st.set_page_config(page_title="Credit Risk Scorer", page_icon=":material/credit_card:",
                   layout="wide", initial_sidebar_state="collapsed")
st.html(APP_DIR / "styles.css")


def component(name: str):
    folder = APP_DIR / "components" / name
    html, css, js = ((folder / f"{name}.{ext}").read_text("utf-8") for ext in ("html", "css", "js"))
    return st.components.v2.component(name, html=html, css=css, js=js)


scorecard, crowd = component("scorecard"), component("crowd")


@st.cache_resource
def load_artifacts():
    meta = train.load_metadata()
    preds = pd.read_csv(config.TABLES_DIR / "predictions.csv")
    examples = pd.read_csv(config.TABLES_DIR / "example_customers.csv")
    intervals = pd.read_csv(config.TABLES_DIR / "test_intervals.csv", index_col="result")
    return train.load_model(), meta, preds, examples, intervals


model, meta, preds, examples, intervals = load_artifacts()
reference = pd.Series(meta["reference_profile"])[config.BEHAVIOUR]
test = preds[preds["split"] == "test"]


@st.cache_data
def policy(cost_missed: float, cost_false_alarm: float) -> dict:
    """The cheapest threshold for these costs, and what it does to the test customers."""
    costs = {"cost_missed": cost_missed, "cost_false_alarm": cost_false_alarm}
    oof = preds[preds["split"] == "train_oof"]
    y, p = test[config.TARGET], test["probability"]
    threshold = evaluation.best_threshold(oof[config.TARGET], oof["probability"], **costs)
    summary = evaluation.decision_summary(y, p, threshold, **costs)
    no_model = evaluation.no_model_cost(y, **costs)
    curve = evaluation.cost_curve(y, p, **costs)
    columns = ["threshold", "cost_per_customer", "tp", "fp", "fn"]
    return {
        **{k: summary[k] for k in ("threshold", "recall", "flagged_rate", "precision")},
        **no_model,
        "saving": 1 - summary["cost_per_customer"] / min(no_model.values()),
        "curve": curve[columns].astype(object).to_numpy().tolist(),
    }


@st.cache_data
def test_people() -> list[list[int]]:
    """Every test customer as [risk in tenths of a percent, defaulted]."""
    return np.column_stack([(test["probability"] * 1000).round(), test[config.TARGET]]) \
             .astype(int).tolist()


@st.cache_data(max_entries=500)
def score(values: tuple) -> pd.DataFrame:
    customer = pd.DataFrame([values], columns=config.BEHAVIOUR)
    return explain.reason_codes(model, customer, reference)


def describe(row: pd.Series) -> str:
    """A short name for an example customer, taken from their repayment history."""
    late = [m for m, c in zip(config.MONTHS, config.STATUS, strict=True) if row[c] >= 1]
    if not late:
        return "Never late"
    return "Late right now" if late[0] == config.MONTHS[0] else f"Late in {late[0]}"


def change(decisive: dict | None, line: float) -> str:
    """What it would take to change the decision, in a sentence."""
    if not decisive:
        return "No single factor would."
    factor, risk = decisive["factor"], decisive["probability"]
    # A decimal where rounding would make the risk look equal to the line.
    shown = f"{risk:.1%}" if f"{risk:.0%}" == f"{line:.0%}" else f"{risk:.0%}"
    if decisive["changes"]:
        return (f"If “{factor}” were typical, the risk would be {shown} and they would "
                f"{'' if risk >= line else 'not '}be flagged.")
    return (f"No single factor would. The closest is “{factor}”: if it were typical, the risk "
            f"would still be {shown}, {'above' if risk >= line else 'below'} the "
            f"{line:.0%} line.")


def section(title: str, text: str = "", level: int = 2) -> None:
    body = f"<p>{text}</p>" if text else ""
    st.html(f'<div class="section"><h{level}>{title}</h{level}>{body}</div>')


# --- Opening -------------------------------------------------------------------
headline_saving = 1 - (meta["test_decision"]["cost_per_customer"]
                       / min(meta["test_no_model_cost"].values()))
st.html(f"""
<div class="masthead"><strong>Credit Risk Scorer</strong>
  <nav><a href="{GITHUB}" target="_blank">Code</a>
       <a href="{LINKEDIN}" target="_blank">Siddharth Rajak</a></nav></div>
<div class="opening">
  <h1>Will this customer miss next month’s payment?</h1>
  <p>A machine learning model gives the odds, the reasons and a decision. On {len(test):,}
     customers it had never seen, its decisions cost {headline_saving:.0%} less than the best
     rule without a model.</p>
</div>
""")

# --- Score one customer --------------------------------------------------------
# The cost sliders sit further down the page, so their values are read from the session.
st.session_state.setdefault("cost_missed", config.COST_MISSED_DEFAULT)
st.session_state.setdefault("cost_alarm", config.COST_FALSE_ALARM)
rules = policy(st.session_state["cost_missed"], st.session_state["cost_alarm"])

names = [describe(row) for _, row in examples.iterrows()]
choice = st.segmented_control("Pick a real customer from the test set", names, default=names[-1],
                              key="customer", required=True)
row = examples.iloc[names.index(choice)]
verdict_slot = st.container()

edit_side, why_side = st.columns([7, 5], gap="medium")
with edit_side, st.container(key="edit"):
    section("Change their history", "Edit any cell. The score above updates straight away.", 3)
    limit = st.number_input("Credit limit (NT$)", min_value=10_000, max_value=1_000_000,
                            value=int(row["LIMIT_BAL"]), step=10_000, key=f"limit_{row['ID']}")
    history = pd.DataFrame({
        "Month": config.MONTHS,
        "Repayment status": [config.STATUS_LABELS[int(row[c])] for c in config.STATUS],
        "Balance": [int(row[c]) for c in config.BILLS],
        "Paid": [int(row[c]) for c in config.PAYMENTS],
    })
    edited = st.data_editor(
        history, hide_index=True, width="stretch", key=f"months_{row['ID']}", disabled=["Month"],
        column_config={
            "Month": st.column_config.TextColumn(width="small"),
            "Repayment status": st.column_config.SelectboxColumn(options=STATUS_OPTIONS,
                                                                 required=True, width="medium"),
            "Balance": st.column_config.NumberColumn(format="localized", step=1000, required=True),
            "Paid": st.column_config.NumberColumn(format="localized", step=1000, min_value=0,
                                                  required=True),
        },
    )
    st.caption("September is the latest month. Amounts are in New Taiwan dollars, 2005.")

statuses = [LABEL_TO_CODE[s] for s in edited["Repayment status"]]
values = (limit, *statuses, *edited["Balance"], *edited["Paid"])
is_original = list(values) == row[config.BEHAVIOUR].tolist()
reasons = score(values)
p = float(reasons["probability"].iloc[0])

with verdict_slot:
    scorecard(key="scorecard", data={
        "customer": f"Customer {row['ID']}" + ("" if is_original else ", edited"),
        "limit": int(limit),
        "months": [{"name": m, "late": max(int(s), 0)}
                   for m, s in zip(config.MONTHS, statuses, strict=True)][::-1],
        "probability": p,
        "band": evaluation.risk_band(p),
        "threshold": rules["threshold"],
        "flagged": p >= rules["threshold"],
        "percentile": float((test["probability"] < p).mean()),
        "population": len(test),
        "histogram": np.histogram(test["probability"], HISTOGRAM_BINS, (0, 0.9))[0].tolist(),
    })

line = rules["threshold"]
with why_side, st.container(key="why"):
    section("Why this score?", "Points added to or taken off the risk, compared with a typical "
            "customer who paid.", 3)
    points = reasons.set_index("factor")["contribution"] * 100
    low, high = min(points.min(), 0), max(points.max(), 0)
    span = max(high - low, 10)
    zero = -low / span * 100
    bars = ""
    for factor, value in points.items():
        side = "up" if value > 0 else "down"
        label = f"{value:+.0f}".replace("-", "−") if abs(value) >= 0.5 else "0"
        bars += (f'<li><span>{factor}</span><b>{label}</b><div class="track">'
                 f'<div class="fill {side}" style="width:{abs(value) / span * 100:.1f}%"></div>'
                 f"</div></li>")
    st.html(f'<ul class="reasons" style="--zero:{zero:.1f}%">{bars}</ul>')
    st.html('<div class="section"><h4>What would change the decision?</h4>'
            f"<p>{change(explain.decisive_factor(reasons, line), line)}</p></div>")

# --- The policy on the whole test set ------------------------------------------
with st.container(key="policy"):
    words, sliders = st.columns([6, 5], gap="large")
    with words:
        section("Every dot is a real customer. Where should the bank draw the line?",
                "Missing a defaulter costs more than checking on someone who would have paid. "
                "Say how much more, and the model moves the line to where mistakes cost least.")
    with sliders:
        st.slider("Cost of missing a defaulter", 1.0, 20.0, step=0.5, format="%.1f",
                  key="cost_missed")
        st.slider("Cost of a false alarm", 0.5, 5.0, step=0.5, format="%.1f", key="cost_alarm")
    crowd(key="crowd", data={**rules, "people": test_people()})

# --- Evidence ------------------------------------------------------------------
section("Can you trust the number?",
        "Accuracy is not enough for a credit decision. The probabilities have to be right, the "
        "model has to beat simpler ones, and it has to work for every group of people.")


def styled(chart: alt.Chart, height: int) -> alt.Chart:
    return (chart.properties(height=height, background="transparent",
                             padding={"left": 4, "right": 4, "top": 4, "bottom": 4})
            .configure(font="Archivo, sans-serif")
            .configure_view(stroke=None)
            .configure_axis(labelColor=INK_SOFT, titleColor=INK_SOFT, titleFontWeight="normal",
                            labelFontSize=12, titleFontSize=13, gridColor=GRID, domain=False,
                            ticks=False, labelPadding=8, titlePadding=10))


left, right = st.columns(2, gap="medium")
with left, st.container(key="calibration"):
    groups = evaluation.calibration_table(test[config.TARGET], test["probability"])
    ninth = groups.iloc[8]
    section(f"When it says {ninth['predicted']:.0%}, about {ninth['observed']:.0%} default",
            f"The {len(test):,} test customers in ten equal groups, from safest to riskiest.", 3)
    axis = alt.Axis(format="%", values=[0, 0.2, 0.4, 0.6, 0.8])
    scale = alt.Scale(domain=[0, 0.8])
    perfect = alt.Chart(pd.DataFrame({"v": [0, 0.8]})).mark_line(
        color=INK_SOFT, strokeDash=[6, 4], strokeWidth=1.5).encode(x=alt.X("v:Q"), y=alt.Y("v:Q"))
    dots = alt.Chart(groups).mark_circle(size=150, color=BLUE, opacity=1, stroke="#fff",
                                         strokeWidth=2).encode(
        x=alt.X("predicted:Q", title="Risk the model predicted", axis=axis, scale=scale),
        y=alt.Y("observed:Q", title="Share who really defaulted", axis=axis, scale=scale),
        tooltip=[alt.Tooltip("predicted:Q", format=".1%", title="Predicted"),
                 alt.Tooltip("observed:Q", format=".1%", title="Defaulted"),
                 alt.Tooltip("customers:Q", title="Customers")])
    st.altair_chart(styled(perfect + dots, 330), theme=None, width="stretch")

with right, st.container(key="comparison"):
    section("Each step up had to earn its place",
            "ROC-AUC in 5-fold cross-validation. 0.5 is guessing, 1 is perfect.", 3)
    labels = {"Baseline (predict average)": "Guess the average",
              "Logistic regression": "Logistic regression",
              "Gradient boosting (default settings)": "Gradient boosting",
              "Gradient boosting (tuned)": "Gradient boosting, tuned"}
    models = pd.DataFrame([{"model": labels[k], "auc": v["roc_auc"], "final": "tuned" in k}
                           for k, v in meta["cv_scores"].items()])
    base = alt.Chart(models).encode(
        y=alt.Y("model:N", sort=None, title=None,
                axis=alt.Axis(labelFontSize=14, labelColor=INK, labelLimit=190)),
        x=alt.X("auc:Q", title=None, scale=alt.Scale(domain=[0.5, 0.83]), axis=None),
        tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("auc:Q", format=".3f",
                                                                    title="ROC-AUC")])
    bars = base.mark_bar(size=20, cornerRadiusEnd=4).encode(
        x2=alt.datum(0.5),
        color=alt.condition("datum.final", alt.value(BLUE), alt.value("#a9bcc4")))
    values = base.mark_text(align="left", dx=8, fontSize=15, fontWeight=600, color=INK,
                            font="Archivo, sans-serif").encode(
        text=alt.Text("auc:Q", format=".3f"))
    st.altair_chart(styled(bars + values, 220), theme=None, width="stretch")
    final = meta["test_scores"]["Gradient boosting (tuned)"]
    st.html(f'<div class="section"><p>On the held-out test set, used once at the very end, the '
            f'final model scored <strong style="color:{INK}">{final["roc_auc"]:.3f}</strong>. '
            f"That is close to the cross-validated estimate, so it did not overfit.</p></div>")
    auc, saving = intervals.loc["roc_auc"], intervals.loc["saving"]
    st.caption(f"Resampling the test customers 1,000 times gives a 95% range of "
               f"{auc['low']:.3f} to {auc['high']:.3f} for that score, and {saving['low']:.0%} to "
               f"{saving['high']:.0%} for the saving at the default costs.")

with st.container(key="fairness"):
    rates = pd.concat([
        pd.read_csv(config.TABLES_DIR / f"fairness_{name.lower().replace(' ', '_')}.csv")
          .assign(prefix="Age " if name == "Age" else "")
        for name in ["Sex", "Age", "Education", "Marital status"]])
    rates["group"] = rates["prefix"] + rates["group"]
    section("It never sees sex, age, education or marital status",
            f"Those columns are kept out of the model and used only to check it. In every group it "
            f"catches between {rates['recall'].min():.0%} and {rates['recall'].max():.0%} of "
            f"defaulters. False alarms are higher where more people really do default. The README "
            f"explains that trade-off.", 3)
    rates = rates.rename(columns={"recall": "Defaulters caught",
                                  "false_positive_rate": "False alarms"})
    measures = ["Defaulters caught", "False alarms"]
    st.html(f'<ul class="key"><li style="--dot:{RED}">{measures[0]}</li>'
            f'<li style="--dot:{BLUE}">{measures[1]}</li></ul>')
    rates = rates.melt(["group", "customers"], measures, "measure", "rate")
    fair = alt.Chart(rates).mark_circle(size=130, opacity=1, stroke="#fff", strokeWidth=2).encode(
        x=alt.X("rate:Q", title=None, scale=alt.Scale(domain=[0.2, 0.8]),
                axis=alt.Axis(format="%", values=[0.2, 0.4, 0.6, 0.8])),
        y=alt.Y("group:N", title=None, sort=None,
                axis=alt.Axis(labelFontSize=13, labelColor=INK, grid=True)),
        color=alt.Color("measure:N", legend=None,
                        scale=alt.Scale(domain=measures, range=[RED, BLUE])),
        tooltip=[alt.Tooltip("group:N", title="Group"), alt.Tooltip("measure:N", title="Measure"),
                 alt.Tooltip("rate:Q", format=".0%", title="Rate"),
                 alt.Tooltip("customers:Q", format=",", title="Customers")])
    st.altair_chart(styled(fair, 400), theme=None, width="stretch")

# --- How it was built ----------------------------------------------------------
st.html(f"""
<div class="section" style="margin-top:56px"><h2>How it was built</h2></div>
<ol class="build">
  <li><b>Clean</b>30,000 customers of a Taiwanese bank. Undocumented repayment codes decoded from
    the balances.</li>
  <li><b>Compare</b>Three kinds of model, 5-fold cross-validation, training data only.</li>
  <li><b>Tune</b>Random search on log loss, so the probabilities stay honest.</li>
  <li><b>Decide</b>The threshold comes from what mistakes cost, never from 0.5.</li>
  <li><b>Check</b>One run on the test set, reasons for every score, a fairness audit.</li>
  <li><b>Ship</b>Python, scikit-learn and Streamlit, with automated tests, CI and Docker.</li>
</ol>
<div class="colophon">
  <div><strong>Built by Siddharth Rajak</strong>
    <nav><a href="{LINKEDIN}" target="_blank">LinkedIn</a>
         <a href="{GITHUB}" target="_blank">Code on GitHub</a></nav></div>
  <p>A demo, not for real credit decisions. It predicts one month ahead from
    <a href="{UCI}" target="_blank">public 2005 data</a> on one bank, and the costs are
    assumptions you can change. Reasons swap one group of inputs at a time, so they can't show every
    interaction between factors.</p>
</div>
""")
