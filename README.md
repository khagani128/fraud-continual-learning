# Continual Learning for Fraud Detection under Concept Drift

Fraudsters change their tactics over time, and a model trained once quietly becomes useless.
This project compares **model-update strategies** for fraud detection when fraud behaviour changes,
and shows how a **replay buffer** prevents *catastrophic forgetting* when an old fraud pattern returns.

## Live demo

**[Open the interactive demo](https://fraud-continual-learning-69ajuxrvfegduwr6vjn45t.streamlit.app/)**: compare strategies, step through the drift day by day,
and tune the Page-Hinkley drift detector yourself.

## Key results (5 seeds, mean ± std PR-AUC)

| Strategy | Before drift | New fraud tactic | Old tactic returns | Retrains | Train time (s) |
|---|---:|---:|---:|---:|---:|
| Static | 0.930 | 0.055 ± 0.002 | 0.989 ± 0.000 | 0 | 0 |
| Sliding window (5 days) | 0.966 | 0.556 ± 0.032 | 0.878 ± 0.001 | 27 | 31.6 |
| Drift-triggered (Page-Hinkley) | 0.930 | 0.523 ± 0.016 | 0.886 ± 0.012 | 15 | 14.1 |
| **Replay (window + memory buffer)** | 0.937 | **0.680 ± 0.037** | **0.984 ± 0.015** | 27 | 39.3 |

![PR-AUC comparison](results/pr_auc_comparison.png)

**Findings**
- When fraudsters change tactics, the static model's PR-AUC collapses from ~0.93 to ~0.05.
- Retraining on a sliding window recovers, but when the old tactic returns, the window has **forgotten it**
  (PR-AUC drops to ~0.09 on that day).
- A replay buffer of past examples keeps both patterns: best result in every phase, for ~24% more training time
  than the sliding window.
- Drift-triggered retraining reaches sliding-window quality with ~45% fewer retrains and less than half the training time.
- Page-Hinkley also flagged a *natural* shift in PaySim (day 17), where legitimate transaction volume drops sharply.

## Data

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): ~6.3M simulated mobile-money transactions over 31 days.
Fraud appears only in `TRANSFER` and `CASH_OUT`, so only these types are used (~2.77M rows, 8,213 frauds, ~0.3%).
The data is not included in this repository; download it from Kaggle into `data/raw/paysim.csv`.

## Method

**Features:** amount, transaction type, hour of day, sender/receiver balances, balance-error features
(does the ledger add up?), amount-to-balance ratio. Account IDs and `isFlaggedFraud` are excluded.

**Drift scenario (semi-synthetic):** PaySim has almost no natural concept drift, so fraud behaviour is changed on purpose:
- days 0–11: fraudsters empty the whole account (original PaySim behaviour)
- days 12–21: they move only 20–50% of the balance and the ledger looks consistent
- days 22–29: they return to the old tactic (recurring drift)

**Evaluation:** prequential (test-then-train). Every model is trained on days 0–2. Then, each day, models score that day's
transactions, PR-AUC is recorded, and only afterwards are the labels used for updating. Day 30 is excluded
(100% of its transactions are fraud).

| Strategy | Update rule |
|---|---|
| Static | never updated |
| Sliding window | retrained daily on the last 5 days |
| Drift-triggered | Page-Hinkley test on daily PR-AUC; retrained for 5 days after an alarm |
| Replay | retrained daily on the last 5 days + a buffer of older data (up to 5,000 frauds and 50,000 legit transactions) |

All strategies use the same `HistGradientBoostingClassifier`, so differences come only from the update rule.

## Notebooks

| Notebook | Content |
|---|---|
| `01_eda` | Data exploration: fraud types, fraud over time, how fraudsters behave |
| `02_features` | Cleaning and feature engineering |
| `03_static_model` | Static model and why PR-AUC depends on fraud rate |
| `04_drift` | Drift injection, sliding window, Page-Hinkley detector |
| `05_replay` | Recurring drift and catastrophic forgetting |
| `06_final_comparison` | All strategies, cost, 5 seeds |

## How to run

```bash
pip install -r requirements.txt
jupyter notebook
```
Download PaySim into `data/raw/paysim.csv`, then run the notebooks in order.

The demo app only reads the saved results in `results/`, so it runs without the dataset:
```bash
streamlit run app.py```

## Limitations

- PaySim is simulated, and its fraud is easy to separate; results need confirming on real data.
- Drift is semi-synthetic, and only the drift randomness varies between seeds.
- Labels are assumed available at the end of each day; real chargebacks arrive with delay.

## Future work

- Drift-triggered + Replay combined
- Label-delay scenario
- Second dataset (IEEE-CIS Fraud Detection)

## Author

Khagani Sadigov · M.Sc. Intellectual Systems, UNEC
