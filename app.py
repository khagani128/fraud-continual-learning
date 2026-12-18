"""Streamlit demo: continual learning for fraud detection under concept drift.

Run locally from the project root:
    streamlit run app/app.py
"""
import altair as alt
import pandas as pd
import streamlit as st

from demo_data import (COLORS, DRIFT_END, DRIFT_START, EVENTS, PHASE_TEXT, STRATEGIES,
                       load_cost, load_runs, page_hinkley, phase_means, phase_of, summary_table)

REPO_URL = "https://github.com/khagani128/fraud-continual-learning"
MAIN_RUN = "Main run (seed 42)"

st.set_page_config(page_title="Fraud detection under concept drift", page_icon="🛡️", layout="wide")


@st.cache_data
def get_runs() -> pd.DataFrame:
    return load_runs()


runs = get_runs()

# --------------------------------------------------------------------------- charts
COLOR_SCALE = alt.Scale(domain=STRATEGIES, range=COLORS)


def drift_band() -> alt.Chart:
    band = pd.DataFrame({"start": [DRIFT_START - 0.5], "end": [DRIFT_END - 0.5]})
    return alt.Chart(band).mark_rect(color="#9e9e9e", opacity=0.15).encode(x="start:Q", x2="end:Q")


def pr_auc_chart(data: pd.DataFrame, selected_day: int | None = None, height: int = 380) -> alt.LayerChart:
    lines = alt.Chart(data).mark_line(point=alt.OverlayMarkDef(size=45), strokeWidth=2).encode(
        x=alt.X("day:Q", title="Day", scale=alt.Scale(domain=[2.5, 29.5]), axis=alt.Axis(tickMinStep=1)),
        y=alt.Y("pr_auc:Q", title="PR-AUC", scale=alt.Scale(domain=[0, 1.05])),
        color=alt.Color("strategy:N", scale=COLOR_SCALE, title="Strategy",
                        legend=alt.Legend(orient="bottom")),
        tooltip=[alt.Tooltip("day:Q", title="Day"), alt.Tooltip("strategy:N", title="Strategy"),
                 alt.Tooltip("pr_auc:Q", title="PR-AUC", format=".3f"),
                 alt.Tooltip("phase:N", title="Phase")],
    )
    layers = [drift_band(), lines]
    if selected_day is not None:
        rule = pd.DataFrame({"day": [selected_day]})
        layers.append(alt.Chart(rule).mark_rule(color="#333333", strokeDash=[4, 3]).encode(x="day:Q"))
    return alt.layer(*layers).properties(height=height)


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    run = st.selectbox("Experiment run", [MAIN_RUN] + [f"Seed {i}" for i in range(1, 6)],
                       help="The drift is random. Seeds 1–5 repeat the experiment with different random drifts.")
    chosen = st.multiselect("Strategies", STRATEGIES, default=STRATEGIES)
    st.caption("Grey band = days 12–21, when fraudsters use the new tactic.")
    st.divider()
    st.markdown(f"[Code and notebooks on GitHub]({REPO_URL})")
    st.caption("Khagani Sadigov · M.Sc. Intellectual Systems, UNEC")

if not chosen:
    st.warning("Pick at least one strategy in the sidebar.")
    st.stop()

run_data = runs[runs["run"] == run]
shown = run_data[run_data["strategy"].isin(chosen)]

# --------------------------------------------------------------------------- header
st.title("🛡️ Fraud detection under concept drift")
st.markdown(
    "Fraudsters change their tactics, and a model trained once quietly stops working. "
    "This demo compares four ways of keeping a fraud model up to date on **2.8M PaySim transactions**, "
    "when fraudsters switch to a new tactic and later **return to the old one**."
)

tab_overview, tab_days, tab_detector, tab_method = st.tabs(
    ["📊 Overview", "📅 Day by day", "🚨 Drift detector", "⚙️ How it works"])

# --------------------------------------------------------------------------- overview
with tab_overview:
    means = phase_means(runs)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Static model, new tactic", f"{means.loc['Static', 'New tactic']:.2f}",
              f"{means.loc['Static', 'New tactic'] - means.loc['Static', 'Before drift']:+.2f} vs before",
              help="Mean PR-AUC over seeds 1–5. The model never updates.")
    c2.metric("Replay, new tactic", f"{means.loc['Replay', 'New tactic']:.2f}",
              f"{means.loc['Replay', 'New tactic'] - means.loc['Sliding window', 'New tactic']:+.2f} vs sliding window",
              help="Mean PR-AUC over seeds 1–5.")
    c3.metric("Replay, old tactic returns", f"{means.loc['Replay', 'Old tactic returns']:.2f}",
              f"{means.loc['Replay', 'Old tactic returns'] - means.loc['Sliding window', 'Old tactic returns']:+.2f} vs sliding window",
              help="Mean PR-AUC over seeds 1–5.")
    cost = load_cost()
    dt_retrains = int(cost.loc["Drift-triggered", "retrains"])
    daily_retrains = int(cost.loc["Sliding window", "retrains"])
    c4.metric("Drift-triggered retrains", dt_retrains,
              f"{dt_retrains - daily_retrains} vs daily retraining", delta_color="inverse",
              help=f"Main run. Sliding window and Replay retrain every day ({daily_retrains} times).")

    st.subheader(f"Daily PR-AUC · {run}")
    st.altair_chart(pr_auc_chart(shown))

    st.subheader("Summary over 5 seeds")
    st.caption("Mean ± std of PR-AUC per phase across seeds 1–5. Retrains and training time are from the main run.")
    st.dataframe(summary_table(runs))

    st.markdown(
        "**What it shows**\n"
        "- When the tactic changes, the static model collapses from ~0.93 to ~0.05.\n"
        "- The sliding window recovers, but when the old tactic returns it has **forgotten it** "
        "(catastrophic forgetting).\n"
        "- **Replay** keeps a memory buffer of older examples: best in every phase, "
        "for about 24% more training time than the sliding window.\n"
        "- **Drift-triggered** retraining gets close to the sliding window with 15 retrains instead of 27."
    )

# --------------------------------------------------------------------------- day by day
with tab_days:
    days = sorted(run_data["day"].unique())
    day = st.slider("Day", min_value=int(days[0]), max_value=int(days[-1]), value=DRIFT_START)
    phase = phase_of(day)

    st.markdown(f"#### Day {day} · {phase}")
    st.caption(PHASE_TEXT[phase])
    if run == MAIN_RUN and day in EVENTS:
        st.info(EVENTS[day])

    dt_scores = run_data[run_data["strategy"] == "Drift-triggered"].set_index("day")["pr_auc"]
    _, alarms = page_hinkley(dt_scores)
    if day in alarms:
        st.warning("🚨 Page-Hinkley raised a drift alarm today: the drift-triggered model starts retraining.")

    today = run_data[run_data["day"] == day].set_index("strategy")["pr_auc"]
    prev = run_data[run_data["day"] == day - 1].set_index("strategy")["pr_auc"]
    cols = st.columns(len(chosen))
    for col, name in zip(cols, [s for s in STRATEGIES if s in chosen]):
        delta = f"{today[name] - prev[name]:+.2f} vs day {day - 1}" if name in prev.index else None
        col.metric(name, f"{today[name]:.3f}", delta)

    st.altair_chart(pr_auc_chart(shown, selected_day=day))
    st.caption(f"Drift alarms in this run: days {', '.join(map(str, alarms)) if alarms else 'none'}.")

# --------------------------------------------------------------------------- drift detector playground
with tab_detector:
    st.markdown(
        "The **Page-Hinkley test** watches a model's daily error (1 − PR-AUC). It keeps a running mean "
        "and adds up how far each day's error rises above it. When that running sum climbs more than the "
        "**threshold**, it raises an alarm. Here it watches the **static model**, which never adapts, "
        "so you can see when a bank would have been warned."
    )
    s1, s2, s3 = st.columns(3)
    threshold = s1.slider("Threshold (λ)", 0.05, 1.0, 0.20, 0.05,
                          help="Lower = more sensitive, more false alarms. Higher = later detection.")
    delta = s2.slider("Delta (δ)", 0.0, 0.10, 0.01, 0.005,
                      help="Day-to-day fluctuation that is treated as normal.")
    min_obs = s3.slider("Warm-up days", 1, 7, 3,
                        help="Days the detector observes before it may raise an alarm.")

    static_scores = run_data[run_data["strategy"] == "Static"].set_index("day")["pr_auc"]
    stats, ph_alarms = page_hinkley(static_scores, delta=delta, threshold=threshold, min_obs=min_obs)

    false_alarms = [d for d in ph_alarms if d < DRIFT_START]
    detections = [d for d in ph_alarms if d >= DRIFT_START]
    m1, m2, m3 = st.columns(3)
    m1.metric("Alarms", len(ph_alarms))
    m2.metric("False alarms (before day 12)", len(false_alarms), delta_color="inverse")
    if detections:
        lag = detections[0] - DRIFT_START
        m3.metric("Detection delay", "same day" if lag == 0 else f"{lag} day{'s' if lag > 1 else ''}")
    else:
        m3.metric("Detection delay", "not detected")

    score_df = static_scores.rename("pr_auc").reset_index()
    alarm_df = pd.DataFrame({"day": ph_alarms})
    alarm_rules = alt.Chart(alarm_df).mark_rule(color="#ec4647", strokeWidth=2)
    score_chart = alt.layer(
        drift_band(),
        alt.Chart(score_df).mark_line(point=True, color=COLORS[0], strokeWidth=2).encode(
            x=alt.X("day:Q", title="Day", scale=alt.Scale(domain=[2.5, 29.5])),
            y=alt.Y("pr_auc:Q", title="Static model PR-AUC", scale=alt.Scale(domain=[0, 1.05])),
            tooltip=[alt.Tooltip("day:Q"), alt.Tooltip("pr_auc:Q", format=".3f", title="PR-AUC")]),
        alarm_rules.encode(x="day:Q") if ph_alarms else alt.Chart(score_df).mark_point(opacity=0),
    ).properties(height=260, title="What the detector sees (red lines = alarms)")

    stat_chart = alt.layer(
        drift_band(),
        alt.Chart(stats).mark_area(color="#ec4647", opacity=0.25, line={"color": "#ec4647"}).encode(
            x=alt.X("day:Q", title="Day", scale=alt.Scale(domain=[2.5, 29.5])),
            y=alt.Y("statistic:Q", title="Page-Hinkley statistic"),
            tooltip=[alt.Tooltip("day:Q"), alt.Tooltip("statistic:Q", format=".3f")]),
        alt.Chart(pd.DataFrame({"threshold": [threshold]})).mark_rule(
            color="#333333", strokeDash=[4, 3]).encode(y="threshold:Q"),
    ).properties(height=220, title="Test statistic vs threshold (dashed); it resets after each alarm")

    st.altair_chart(score_chart)
    st.altair_chart(stat_chart)
    st.caption(
        "The test only reacts to rising error. When the old tactic returns on day 22, the static model "
        "gets *better* again, so no alarm is expected there."
    )

# --------------------------------------------------------------------------- method
with tab_method:
    st.markdown(f"""
#### Data
[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1): ~6.3M simulated mobile-money transactions over 31 days.
Fraud occurs only in `TRANSFER` and `CASH_OUT`, so only those are used: ~2.77M rows, 8,213 frauds.

#### Drift scenario
PaySim has almost no natural concept drift, so the fraud behaviour is changed on purpose:

| Days | Fraud behaviour |
|---|---|
| 0–11 | empty the whole account (original PaySim) |
| 12–21 | move only 20–50% of the balance; every ledger looks consistent |
| 22–29 | back to emptying the account (recurring drift) |

#### Evaluation: test-then-train
Every model is trained on days 0–2. Each following day, the models first score that day's transactions
(PR-AUC is recorded), and only then are the day's labels used to update them. Day 30 is excluded:
all of its transactions are fraud.

#### Strategies
| Strategy | Update rule |
|---|---|
| Static | trained once, never updated |
| Sliding window | retrained every day on the last 5 days |
| Drift-triggered | Page-Hinkley test on daily PR-AUC; retrained for 5 days after each alarm |
| Replay | retrained every day on the last 5 days plus a memory buffer of older data (≤5,000 frauds, ≤50,000 legitimate) |

All strategies use the same `HistGradientBoostingClassifier`, so differences come only from the update rule.

#### Why PR-AUC
Only ~0.3% of transactions are fraud. A model that never flags anything scores 99.7% accuracy,
so accuracy is useless here. PR-AUC measures how well frauds are ranked above legitimate transactions.

#### Limitations
- PaySim is simulated, and its fraud is easy to separate; results need confirming on real data.
- The drift is semi-synthetic; seeds only change the randomness of the drift.
- Labels are assumed to arrive at the end of each day; real chargebacks arrive later.

[Full code and notebooks]({REPO_URL})
""")
