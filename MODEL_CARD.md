# Model card: Credit Risk Scorer

A one-page summary of what the model is for, how well it works and where it should not be used. The [README](README.md) has the full story.

## The model

| | |
|---|---|
| **Predicts** | The probability that a credit card customer misses next month's payment |
| **Type** | Histogram gradient boosting (scikit-learn), tuned by random search on log loss |
| **Inputs** | 19 columns: credit limit, and six months of repayment status, balances and payments |
| **Not used** | Sex, age, education and marital status. They are kept only to audit the decisions |
| **Output** | A probability, a risk band, a flag for review, and the reasons behind the score |
| **Made by** | Siddharth Rajak, as a portfolio project. MIT license |

## Data

30,000 customers of one Taiwanese bank, April to September 2005 ([UCI](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)). 22% defaulted. 24,000 customers were used for training and 6,000 were held out and used once, at the end.

## Results on the held-out customers

| | Result | 95% range |
|---|---|---|
| ROC-AUC | 0.780 | 0.766 to 0.795 |
| PR-AUC | 0.558 | 0.529 to 0.588 |
| ROC-AUC gain over logistic regression | 0.033 | 0.024 to 0.041 |
| Defaulters caught at the default line (17%) | 72% | 70% to 75% |
| Saving over the best rule without a model | 27% | 23% to 31% |

The ranges come from resampling the test customers 1,000 times. They don't cover retraining the model or a change in the population.

## Intended use

- Showing how a credit model can be built, explained, audited and turned into a decision.
- Learning and discussion.

**Not for** real lending decisions, setting prices or limits, customers outside this dataset, or predicting further than one month ahead.

## Known limits

- **Old and narrow data.** One bank, one country, 2005. It would have to be retrained and validated before any real use.
- **The costs are assumed.** The default line treats a missed defaulter as five times as costly as a false alarm. The saving depends heavily on that: see [What if the costs are wrong?](README.md#what-if-the-costs-are-wrong)
- **False alarms are uneven.** They range from 28% for graduate school to 41% for high school, following real differences in default rates. See the [fairness audit](README.md#fairness-audit).
- **Reasons describe the model, not the cause.** They swap one group of inputs at a time for a typical customer's. They don't prove that changing a habit would change the outcome.

## Before using anything like this for real

Retrain on recent local data, estimate the costs from actual losses, agree which fairness criterion applies, have a person review flagged customers, and watch calibration every month, because it is what the decision line relies on.
