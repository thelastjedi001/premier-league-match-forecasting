"""
Phase 7: Interactive dashboard for the project.

    streamlit run app.py

Reads only the small files in outputs/, which GitHub Actions refreshes every Friday, so
the deployed dashboard updates itself without the database.
"""

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

OUTPUTS = Path(os.environ.get("DASHBOARD_OUTPUTS", Path(__file__).resolve().parent / "outputs"))
REPO_URL = "https://github.com/thelastjedi001/premier-league-match-forecasting"
MODEL_COLOUR, MARKET_COLOUR = "#4C78A8", "#E45756"
OUTCOME_NAMES = {"H": "Home win", "D": "Draw", "A": "Away win"}
SIDES = {"H": "home", "D": "draw", "A": "away"}

st.set_page_config(page_title="Premier League Forecasting", page_icon="⚽", layout="wide")


@st.cache_data(ttl=3600)
def load_data(folder: str) -> dict:
    return {
        "performance": json.loads((Path(folder) / "model_performance.json").read_text()),
        "upcoming": pd.read_csv(Path(folder) / "upcoming_predictions.csv"),
        "predictions": pd.read_csv(Path(folder) / "test_predictions.csv", parse_dates=["match_date"]),
        "bets": pd.read_csv(Path(folder) / "bets.csv", parse_dates=["match_date"]),
        "teams": pd.read_csv(Path(folder) / "team_table.csv"),
    }


def percent(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    return df.assign(**{c: df[c] * 100 for c in cols})


def prob_column(label: str) -> st.column_config.ProgressColumn:
    return st.column_config.ProgressColumn(label, format="%.0f%%", min_value=0, max_value=100)


def favourite(df: pd.DataFrame, source: str) -> pd.Series:
    probs = df[[f"{source}_{side}_prob" for side in SIDES.values()]].to_numpy()
    return pd.Series(np.array(list(SIDES))[probs.argmax(axis=1)], index=df.index)


def prob_of_result(df: pd.DataFrame, source: str) -> pd.Series:
    return pd.Series(
        [row[f"{source}_{SIDES[row['result']]}_prob"] for _, row in df.iterrows()], index=df.index)


data = load_data(str(OUTPUTS))
perf, upcoming, predictions, bets, teams = (
    data["performance"], data["upcoming"], data["predictions"], data["bets"], data["teams"])
model_scores, market_scores, backtest = perf["test"]["model"], perf["test"]["market"], perf["backtest"]

# ---------------------------------------------------------------- header
st.title("⚽ Premier League Match Forecasting")
st.markdown(
    "**Can a model beat the betting market?** A model built on team form and strength "
    "forecasts matches almost as well as the bookmakers, but betting on its disagreements "
    "with them has lost money, and a luck test finds no evidence of a real edge."
)
st.caption(
    f"Results up to {perf['results_through']} · refreshed {perf['updated_at']} by an automated "
    f"weekly pipeline · [Code and method on GitHub]({REPO_URL})"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Model accuracy", f"{model_scores['accuracy']:.1%}",
          f"{(model_scores['accuracy'] - market_scores['accuracy']) * 100:+.1f} pts vs market")
c2.metric("Model log loss (lower is better)", f"{model_scores['log_loss']:.3f}",
          f"{model_scores['log_loss'] - market_scores['log_loss']:+.3f} vs market", delta_color="inverse")
c3.metric(f"Betting backtest ROI ({backtest['bets']:.0f} bets of £10)", f"{backtest['roi']:.1%}")
c4.metric("Luck test: no-skill bettors who did as well", f"{backtest['luck_test_share_as_good']:.0%}")

tab_next, tab_recent, tab_teams, tab_model, tab_backtest, tab_about = st.tabs(
    ["Next fixtures", "Recent results", "Team ratings", "Model vs market", "Betting backtest", "About"])

# ---------------------------------------------------------------- next fixtures
with tab_next:
    st.subheader("Next fixtures: model vs market")
    if upcoming.empty:
        st.info(
            "No Premier League fixtures with odds are published yet (usually an international "
            "break). Forecasts appear after the next Friday update.")
    else:
        prob_cols = [f"{s}_{side}_prob" for s in ["model", "mkt"] for side in SIDES.values()]
        table = percent(upcoming, prob_cols).assign(
            match=upcoming["home_team"] + " v " + upcoming["away_team"])
        st.dataframe(
            table[["match_date", "kickoff", "match", *prob_cols]],
            hide_index=True, width="stretch",
            column_config={
                "match_date": "Date", "kickoff": "Kick-off", "match": "Match",
                "model_home_prob": prob_column("Model: home"),
                "model_draw_prob": prob_column("Model: draw"),
                "model_away_prob": prob_column("Model: away"),
                "mkt_home_prob": prob_column("Market: home"),
                "mkt_draw_prob": prob_column("Market: draw"),
                "mkt_away_prob": prob_column("Market: away"),
            })
        st.caption(
            "Market probabilities come from average bookmaker odds with the margin removed. "
            "Where the model disagrees, history says the market is usually right: these are "
            "forecasts, not betting tips.")

# ---------------------------------------------------------------- recent results
with tab_recent:
    st.subheader("How the forecasts did on the latest matches")
    recent = predictions.sort_values("match_date", ascending=False).head(20).copy()
    recent["Match"] = recent["home_team"] + " v " + recent["away_team"]
    recent["Result"] = recent["result"].map(OUTCOME_NAMES)
    recent["Model's pick"] = favourite(recent, "model").map(OUTCOME_NAMES)
    recent["Market's pick"] = favourite(recent, "mkt").map(OUTCOME_NAMES)
    recent["model_on_result"] = prob_of_result(recent, "model") * 100
    recent["market_on_result"] = prob_of_result(recent, "mkt") * 100

    model_right = (recent["Model's pick"] == recent["Result"]).sum()
    market_right = (recent["Market's pick"] == recent["Result"]).sum()
    st.markdown(f"Of the last {len(recent)} matches, the model's favourite won **{model_right}** "
                f"and the market's favourite won **{market_right}**.")
    st.dataframe(
        recent[["match_date", "Match", "Result", "Model's pick", "Market's pick",
                "model_on_result", "market_on_result"]],
        hide_index=True, width="stretch",
        column_config={
            "match_date": st.column_config.DateColumn("Date", format="D MMM YYYY"),
            "model_on_result": prob_column("Model's chance for the result"),
            "market_on_result": prob_column("Market's chance for the result"),
        })

# ---------------------------------------------------------------- team ratings
with tab_teams:
    st.subheader("Team strength right now (Elo rating)")
    st.markdown("Elo goes up after a win and down after a loss, more so after a surprise. "
                "1500 is a typical Premier League side.")
    elo_chart = alt.Chart(teams).mark_bar(color=MODEL_COLOUR, clip=True).encode(
        x=alt.X("elo:Q", title="Elo rating",
                scale=alt.Scale(domain=[1400, teams["elo"].max() + 20], zero=False)),
        x2=alt.datum(1400),
        y=alt.Y("team:N", sort="-x", title=None),
        tooltip=["team", alt.Tooltip("elo:Q", format=".0f"), "form", "points_last5"],
    ).properties(height=520)
    st.altair_chart(elo_chart, use_container_width=True)
    st.dataframe(
        teams, hide_index=True, width="stretch",
        column_config={
            "team": "Team", "played": "Played",
            "elo": st.column_config.NumberColumn("Elo", format="%.0f"),
            "points_last5": "Points (last 5)", "goals_for_last5": "Scored (last 5)",
            "goals_against_last5": "Conceded (last 5)", "form": "Form (oldest → newest)",
        })

# ---------------------------------------------------------------- model vs market
with tab_model:
    st.subheader(f"Scores on {perf['test']['matches']} unseen matches "
                 f"({', '.join(perf['test']['seasons'])})")
    st.dataframe(pd.DataFrame({
        "Forecast": ["Our model", "Betting market"],
        "Log loss (lower is better)": [model_scores["log_loss"], market_scores["log_loss"]],
        "Brier score (lower is better)": [model_scores["brier"], market_scores["brier"]],
        "Accuracy": [f"{model_scores['accuracy']:.1%}", f"{market_scores['accuracy']:.1%}"],
    }), hide_index=True)

    left, right = st.columns(2)
    with left:
        st.markdown("**Running log loss, match by match**")
        ordered = predictions.sort_values("match_date").reset_index(drop=True)
        running = pd.DataFrame({
            "match_date": ordered["match_date"],
            "Our model": -np.log(prob_of_result(ordered, "model")).expanding(min_periods=50).mean(),
            "Betting market": -np.log(prob_of_result(ordered, "mkt")).expanding(min_periods=50).mean(),
        }).dropna().melt("match_date", var_name="Forecast", value_name="Log loss")
        st.altair_chart(alt.Chart(running).mark_line().encode(
            x=alt.X("match_date:T", title=None),
            y=alt.Y("Log loss:Q", scale=alt.Scale(zero=False)),
            color=alt.Color("Forecast:N", scale=alt.Scale(range=[MARKET_COLOUR, MODEL_COLOUR]),
                            legend=alt.Legend(orient="bottom", title=None)),
        ).properties(height=320), use_container_width=True)
        st.caption("Average so far, starting from the 50th match. The market's line stays below "
                   "the model's: it is the better forecaster.")

    with right:
        st.markdown("**Calibration: forecast vs reality (home wins)**")
        bands = pd.cut(predictions["model_home_prob"], [0, .2, .3, .4, .5, .6, .7, 1])
        calib = predictions.assign(home_win=(predictions["result"] == "H").astype(float)).groupby(
            bands, observed=True).agg(forecast=("model_home_prob", "mean"), actual=("home_win", "mean"),
                                      matches=("home_win", "size")).reset_index(drop=True)
        diagonal = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(
            strokeDash=[4, 4], color="#999999").encode(x="x:Q", y="y:Q")
        points = alt.Chart(calib).mark_line(point=True, color=MODEL_COLOUR).encode(
            x=alt.X("forecast:Q", title="Model's home-win forecast", axis=alt.Axis(format="%")),
            y=alt.Y("actual:Q", title="Actual home-win rate", axis=alt.Axis(format="%")),
            tooltip=[alt.Tooltip("forecast:Q", format=".0%"), alt.Tooltip("actual:Q", format=".0%"), "matches"],
        )
        st.altair_chart((diagonal + points).properties(height=320), use_container_width=True)
        st.caption("Points below the dashed line mean the model is too optimistic about home "
                   "teams: home advantage fell after the seasons it learned from.")

# ---------------------------------------------------------------- backtest
with tab_backtest:
    st.subheader("Betting on the model's disagreements with the market")
    st.markdown(
        "Rule: bet £10 wherever **model probability × odds − 1** is above 15% (a threshold chosen "
        "on the 2024-25 season, before testing). Odds are the average across bookmakers.")
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Bets", f"{backtest['bets']:.0f}")
    b2.metric("Win rate", f"{backtest['win_rate']:.1%}")
    b3.metric("Average odds", f"{backtest['avg_odds']:.2f}")
    b4.metric("Profit", f"−£{abs(backtest['profit']):,.0f}" if backtest["profit"] < 0 else f"£{backtest['profit']:,.0f}")

    pnl = alt.Chart(bets).mark_line(color=MODEL_COLOUR).encode(
        x=alt.X("match_date:T", title=None),
        y=alt.Y("cumulative_profit:Q", title="Cumulative profit (£)"),
        tooltip=[alt.Tooltip("match_date:T", title="Date"), "home_team", "away_team", "bet_on",
                 alt.Tooltip("odds:Q", format=".2f"), alt.Tooltip("cumulative_profit:Q", format=",.0f")],
    )
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color="#666666").encode(y="y:Q")
    st.altair_chart((zero + pnl).properties(height=340), use_container_width=True)

    by_outcome = bets.groupby("bet_on").agg(bets=("profit", "size"), win_rate=("won", "mean"),
                                            profit=("profit", "sum")).reindex(list(OUTCOME_NAMES))
    by_outcome["roi"] = by_outcome["profit"] / (10 * by_outcome["bets"])
    by_outcome.index = by_outcome.index.map(OUTCOME_NAMES)
    st.markdown("**By type of bet**")
    st.dataframe(by_outcome.rename_axis("Bet on").reset_index(), hide_index=True, column_config={
        "win_rate": st.column_config.NumberColumn("Win rate", format="percent"),
        "profit": st.column_config.NumberColumn("Profit (£)", format="%.0f"),
        "roi": st.column_config.NumberColumn("ROI", format="percent"),
    })
    st.markdown(
        "**Why it loses (adverse selection):** the model sees its biggest \"value\" exactly where "
        "it disagrees most with the market, and that is where it is most often wrong. The market "
        "also knows about injuries, line-ups and transfers. Home bets lose most, because home "
        "advantage has fallen since the seasons the model learned from.")

# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("How it works")
    st.markdown(f"""
1. **Data pipeline:** results, match stats and bookmaker odds for every Premier League match since
   2021-22, from [football-data.co.uk](https://www.football-data.co.uk/), loaded into SQLite.
2. **SQL exploration:** home advantage, bookmaker calibration and margin, teams that beat the market.
3. **Features:** Elo ratings, form, goals and shots on target over the last 5 games, rest days,
   all known before kick-off and checked with a leakage test.
4. **Model:** logistic regression, chosen over gradient boosting on a validation season and
   tested once on unseen seasons. It never sees the odds.
5. **Backtest:** bets on disagreements with the market, with a Monte Carlo luck test.
6. **Automation:** GitHub Actions runs unit tests and the whole pipeline every Friday and
   publishes the results this dashboard reads.

Built by **Adeloye Jedidiah** · [Code, notebooks and full write-up on GitHub]({REPO_URL})
""")
