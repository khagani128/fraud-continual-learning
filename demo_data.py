"""Data loading and small computations for the Streamlit demo (no Streamlit imports here)."""
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
RESULTS_DIR = _HERE / "results" if (_HERE / "results").exists() else _HERE.parent / "results"
STRATEGIES = ["Static", "Sliding window", "Drift-triggered", "Replay"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # fixed order, matches STRATEGIES

DRIFT_START, DRIFT_END = 12, 22  # new tactic on days 12-21, old tactic returns on day 22

PHASES = ["Before drift", "New tactic", "Old tactic returns"]
PHASE_FROM_AZ = {
    "1. Əvvəl": "Before drift",
    "2. Yeni taktika": "New tactic",
    "3. Köhnə qayıdır": "Old tactic returns",
}

PHASE_TEXT = {
    "Before drift": "Fraudsters empty the whole account; the sender's ledger stays consistent. "
                    "This is the original PaySim behaviour that every model was trained on.",
    "New tactic": "Fraudsters move only 20–50% of the balance and keep every ledger consistent, "
                  "so the features the models rely on stop working.",
    "Old tactic returns": "Fraudsters switch back to emptying the account. "
                          "Models that only remember recent days have to relearn it.",
}

EVENTS = {
    12: "Fraudsters switch tactics. No model has seen the new pattern yet, so every model fails today.",
    13: "Adaptive models have one day of new labels and start to recover. The static model stays near zero.",
    17: "Natural shift in PaySim: legitimate transaction volume drops sharply. Window-only models stumble; "
        "Replay, which still holds older legitimate data, does not.",
    22: "The old tactic returns. The sliding window now holds only new-tactic days and has forgotten it "
        "(catastrophic forgetting). Replay remembers it from its memory buffer.",
    23: "One day of old-tactic labels is enough for the sliding window to recover.",
}


def phase_of(day: int) -> str:
    if day < DRIFT_START:
        return PHASES[0]
    if day < DRIFT_END:
        return PHASES[1]
    return PHASES[2]


def load_runs() -> pd.DataFrame:
    """All daily results: the main run (seed 42) plus seeds 1-5, in one long table."""
    main = pd.read_csv(RESULTS_DIR / "results_per_day.csv")[["day", "strategy", "pr_auc"]]
    main["run"] = "Main run (seed 42)"
    seeds = pd.read_csv(RESULTS_DIR / "results_5_seeds.csv")
    seeds["run"] = "Seed " + seeds["seed"].astype(str)
    runs = pd.concat([main, seeds.drop(columns="seed")], ignore_index=True)
    runs["phase"] = runs["day"].map(phase_of)
    return runs


def load_cost() -> pd.DataFrame:
    """Retrain count and total training time per strategy (main run)."""
    cost = pd.read_csv(RESULTS_DIR / "summary.csv").set_index("strategy")[["retrains", "seconds"]]
    return cost.reindex(STRATEGIES)


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean ± std of per-seed phase averages over seeds 1-5, plus training cost."""
    seeds = runs[runs["run"].str.startswith("Seed")]
    per_seed = seeds.groupby(["run", "strategy", "phase"])["pr_auc"].mean()
    agg = per_seed.groupby(["strategy", "phase"]).agg(["mean", "std"])
    table = pd.DataFrame(index=STRATEGIES)
    for phase in PHASES:
        m = agg.xs(phase, level="phase")["mean"]
        s = agg.xs(phase, level="phase")["std"]
        table[phase] = [f"{m[st]:.3f} ± {s[st]:.3f}" for st in STRATEGIES]
    cost = load_cost()
    table["Retrains"] = cost["retrains"].astype(int)
    table["Training time (s)"] = cost["seconds"].round(1)
    table.index.name = "Strategy"
    return table


def phase_means(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean PR-AUC per strategy and phase, averaged over seeds 1-5 (numbers for the headline cards)."""
    seeds = runs[runs["run"].str.startswith("Seed")]
    per_seed = seeds.groupby(["run", "strategy", "phase"])["pr_auc"].mean()
    return per_seed.groupby(["strategy", "phase"]).mean().unstack("phase")


def page_hinkley(scores: pd.Series, delta: float = 0.01, threshold: float = 0.2,
                 min_obs: int = 3) -> tuple[pd.DataFrame, list[int]]:
    """Replay the Page-Hinkley test over a daily PR-AUC series (index = day).

    Returns the test statistic per day and the alarm days. Same logic as in the notebooks:
    it watches the error 1 - PR-AUC and fires when the error rises well above its running mean.
    """
    n, mean, cum, cum_min = 0, 0.0, 0.0, 0.0
    rows, alarms = [], []
    for day, score in scores.items():
        error = 1 - score
        n += 1
        mean += (error - mean) / n
        cum += error - mean - delta
        cum_min = min(cum_min, cum)
        stat = cum - cum_min
        alarm = n >= min_obs and stat > threshold
        rows.append({"day": day, "statistic": stat, "alarm": alarm})
        if alarm:
            alarms.append(int(day))
            n, mean, cum, cum_min = 0, 0.0, 0.0, 0.0
    return pd.DataFrame(rows), alarms
