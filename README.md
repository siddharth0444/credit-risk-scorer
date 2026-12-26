# Credit Risk Scorer

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-56%20passing-2EA043?style=flat-square&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)

**Predicts which credit card customers will miss next month's payment, explains each prediction, and turns it into a decision based on what each kind of mistake costs.**

<p align="center">
  <a href="https://siddharth0444.github.io/credit-risk-scorer/"><img src="docs/demo.gif" alt="The app: pick a customer to see their risk on a credit card whose engraving breaks where payments were late, then change the cost of each mistake and watch the decision line move across 6,000 test customers" width="100%" /></a>
</p>

### [Open the live demo →](https://siddharth0444.github.io/credit-risk-scorer/)

Score a customer, see the reasons, and change the cost of each mistake to watch the decision line move. The trained model runs in your browser, so the page opens straight away.

Built on 30,000 real customers of a Taiwanese bank. The emphasis is on what makes a credit model usable in practice: probabilities that can be trusted, a decision threshold set by business cost instead of accuracy, reasons for every score, and an audit of how decisions differ across demographic groups.

## Results

| | Test set (6,000 customers, held out until the end) |
|---|---|
| **ROC-AUC** | **0.780**, 95% range 0.766 to 0.795 (cross-validated estimate: 0.786) |
| **PR-AUC** | **0.558** (no-skill baseline: 0.221) |
| **Calibration** | Predicted and observed default rates within ~2 points in every decile |
| **Decision policy** | Flags 42% of customers and catches **72% of defaulters** |
| **Business value** | **27% lower cost** than the best strategy without a model, 95% range 23% to 31% |

<p align="center">
  <img src="reports/figures/05_cost_curve.png" alt="Expected cost by decision threshold" width="80%" />
</p>

The ranges come from resampling the test customers 1,000 times. On the same resamples the model beats logistic regression by 0.024 to 0.041 ROC-AUC, so the gain is not luck. The [model card](MODEL_CARD.md) sums up the results, the intended use and the limits on one page.

## What makes this different from a typical credit-default project

1. **The threshold comes from business costs, not 0.5.** If missing a defaulter costs 5× a false alarm, the theory for calibrated probabilities says to flag customers above 1/6 ≈ 0.17. The cost-minimising threshold found in the data is **0.17**, an independent confirmation that the probabilities are calibrated. The app lets users change the costs and watch the policy adapt.
2. **Probabilities are checked, not assumed.** The model is tuned on log loss, and calibration is verified overall and within every demographic group.
3. **Demographics are excluded and then audited.** Sex, age, education and marital status are not model inputs. Including them improved ROC-AUC by only 0.002. They are kept solely to audit decisions (see below).
4. **Every score comes with reasons**, in terms a credit officer would use ("latest repayment status raises the risk by 43 points").
5. **The data's quirks are investigated.** Undocumented repayment codes (−2, 0) are decoded from the balances, a column-naming gap (`PAY_0`, `PAY_2`, ...) is fixed, and an inconsistency in how "1 month late" was recorded is documented.
6. **Engineered, tested, reproducible.** One training command, 56 tests (including the app and the website), CI, pinned dependencies, and a test set used exactly once.

## What if the costs are wrong?

The 27% saving assumes that missing a defaulter costs 5 times as much as a false alarm. That is a guess, so the policy is tested against other ratios. Savings are against the best rule without a model, on the test set:

| A missed defaulter costs | Best line | Saving with that line | Saving if the line stays at 17% |
|---|---|---|---|
| 3× a false alarm | 26% | 39% | 33% |
| **5× (assumed)** | **17%** | **27%** | **27%** |
| 8× | 12% | 16% | 3% |
| 10× | 9% | 11% | **−12%** |
| 20× | 5% | 1% | −91% |

- **The line has to move with the costs.** If a miss really costs 10 times as much, keeping the 17% line is worse than flagging everyone.
- **The model is worth less when misses are very expensive.** At 20×, flagging everyone is almost as good, and a simple rule would do.

The full table is in [`reports/tables/cost_sensitivity.csv`](reports/tables/cost_sensitivity.csv).

## Model development

<p align="center">
  <img src="reports/figures/02_model_comparison.png" alt="Model comparison" width="90%" />
</p>

- **Baseline → logistic regression → gradient boosting**, all compared with 5-fold cross-validation on the training set only.
- **Feature engineering** (utilisation, payment-to-bill ratios, months in each repayment status) lifted logistic regression from 0.722 to 0.762 ROC-AUC.
- **Histogram gradient boosting**, tuned by random search on log loss, is the final model. The top tuning results are nearly tied, so the result isn't fragile.
- Test performance (0.780) closely matches the cross-validated estimate (0.786): no overfitting to the data or to the tuning process.

## Explanations

<p align="center">
  <img src="reports/figures/07_importance.png" alt="Grouped permutation importance" width="70%" />
  <img src="reports/figures/08_reasons_low.png" alt="Reason codes for a low-risk customer" width="70%" />
  <img src="reports/figures/10_reasons_very.png" alt="Reason codes for a high-risk customer" width="70%" />
</p>

- **Global:** grouped permutation importance shows that the latest repayment status matters most, followed by earlier repayment history.
- **Per customer:** each group of inputs is replaced by the profile of a typical customer who paid, and the change in predicted risk is that factor's contribution. It's simple, model-agnostic and easy to verify; it can't capture every interaction between factors.
- **What would change the decision:** the app also names the factor that comes closest to changing the outcome, and the risk it would lead to.

## Fairness audit

<p align="center">
  <img src="reports/figures/11_fairness.png" alt="Fairness audit" width="80%" />
</p>

- **Well calibrated for every group**: predicted risk matches actual default rates to within 2 points for every sex, age band, education level and marital status.
- **Recall is nearly equal across sexes** (2-point gap): defaulting men and women are caught at the same rate.
- **False positive rates differ by education** (28% for graduate school vs 41% for high school). The gap follows a real difference in default rates (19% vs 26%). When groups' true rates differ, a model cannot be both calibrated within groups and have equal false positive rates, so a bank must choose which criterion matters for each use. That's a policy decision, documented here instead of being settled silently in code.

## The app

There are two versions with the same design and the same numbers:

- **[The website](https://siddharth0444.github.io/credit-risk-scorer/)** is a static page with the trained model exported into it. It has no server, so it never sleeps. CI publishes it after every push that passes the tests.
- **[The Streamlit app](https://credit-risk-scorer-h3p79hjdzkyvnondvpcp95.streamlit.app/)** runs the model in Python. It is on free hosting, so if it says it is asleep, click the button and give it a minute.

To run either one locally:

```bash
streamlit run app/streamlit_app.py

python scripts/build_site.py && python -m http.server -d _site 8000   # http://localhost:8000
```

- **Score a customer.** Pick a real test-set customer and see the risk, the decision and where they sit among 6,000 others. Edit any month and the score updates. On the website, **Copy link** shares that exact customer, edits and costs. The card's engraving is drawn from their six months of repayments: a late month tears its part of the pattern.
- **Move the decision line.** Every test customer is a dot, sorted by predicted risk. Change what each mistake costs and the line moves to the cheapest threshold. Point anywhere on the chart to see what a different line would do.
- **Check the evidence.** Calibration, the model comparison and the fairness audit, on the same page.

The two animated pieces are plain JavaScript components (`app/components/`) shared by both versions. In the Streamlit app they receive finished numbers from Python. On the website, the 301 trees, the feature engineering, the reason codes and the cost policy are ported to about 70 lines of JavaScript (`site/model.js`). A test runs that port on 3,000 varied customers and requires the same probabilities as scikit-learn to 12 decimal places.

## Limitations

- **One bank, 2005.** Customer behaviour, products and economic conditions differ today and elsewhere; the model would need retraining and validation before any real use.
- **The costs are illustrative.** A real deployment would estimate them from the bank's loss and operations data.
- **One-month horizon** only.
- **Explanations** replace one group of inputs at a time, so they can't capture every interaction. SHAP values would be the natural next step.

## Architecture

```mermaid
flowchart TB
    subgraph P["Training pipeline"]
        direction LR
        A[("UCI credit card<br/>dataset · 30k customers")] --> B["Load and validate<br/>80/20 stratified split"]
        B --> C["5-fold CV comparison<br/>baseline · logistic reg · gradient boosting"]
        C --> D["Random search tuning<br/>on log loss"]
        D --> E["Cost-based threshold<br/>from out-of-fold predictions"]
        E --> F["Final fit and one-time<br/>test-set evaluation"]
    end
    subgraph O["Outputs and app"]
        direction LR
        G["Explainability<br/>importance + reason codes"] --> I[("Model artifact<br/>+ metadata + tables")]
        H["Fairness audit<br/>sex · age · education · marital"] --> I
        I --> J["Streamlit app<br/>score · decision policy · evidence"]
        I --> K["Website<br/>same app, model in the browser"]
    end
    P --> O
```

## Project structure

```text
src/credit_risk/
  config.py        every assumption in one place: columns, costs, risk bands, seeds
  data.py          loading, validation, cleaning, train/test split
  features.py      feature engineering (used inside the model pipeline)
  models.py        baseline, logistic regression, gradient boosting, tuning
  evaluation.py    metrics, calibration, cost-based threshold
  explain.py       grouped permutation importance, reason codes
  fairness.py      per-group audit
  score.py         scores a CSV of customers: python -m credit_risk.score
  train.py         end-to-end pipeline: python -m credit_risk.train
app/
  streamlit_app.py page layout and data
  components/      scorecard (card and verdict) and crowd (6,000 dots), in HTML, CSS and JS
  styles.css       page styles; colours and font are set in .streamlit/config.toml
site/              the website: page, charts and the model in JavaScript
notebooks/         01 data understanding · 02 model evaluation · 03 explainability & fairness
models/            trained model + metadata (hyperparameters, metrics, threshold, versions)
reports/           figures and result tables
tests/             56 tests: data, features, metrics, explanations, fairness, pipeline, app, website
```

## Run it yourself

```bash
git clone https://github.com/siddharth0444/credit-risk-scorer.git
cd credit-risk-scorer
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt && pip install -e .

python scripts/download_data.py      # 30,000 rows from UCI, no account needed
python -m credit_risk.train          # ~1.5 minutes; writes models/ and reports/tables/
pytest                               # 56 tests
streamlit run app/streamlit_app.py
```

### Score your own file

```bash
python -m credit_risk.score reports/tables/example_customers.csv --out scored.csv
```

This works from the committed model, so no download or training is needed. The file needs the 19 input columns, and the result has each customer's probability, risk band, decision and main reason. Add `--cost-missed 10` to move the line for different costs. Files with missing columns or impossible values are refused with a message that says why.

### With Docker

The image serves the app from the committed model, so no data download or training is needed:

```bash
docker build -t credit-risk-scorer .
docker run -p 8501:8501 credit-risk-scorer   # http://localhost:8501
```

## Data

[Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), UCI Machine Learning Repository (CC BY 4.0). Yeh, I. C., & Lien, C. H. (2009). *The comparisons of data mining techniques for the predictive accuracy of probability of default of credit card clients.* Expert Systems with Applications, 36(2), 2473–2480.

## Author

**Siddharth Rajak** · [LinkedIn](https://www.linkedin.com/in/siddharthrajak) · [GitHub](https://github.com/siddharth0444)
