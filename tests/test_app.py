"""Runs the dashboard headlessly and checks every tab renders, with and without fixtures."""

import shutil
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "app.py")
TABS = ["Next fixtures", "Recent results", "Team ratings", "Model vs market", "Betting backtest", "About"]


def run_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=60).run()


def test_dashboard_runs_without_errors():
    app = run_app()
    assert not app.exception
    assert [t.label for t in app.tabs] == TABS
    assert len(app.metric) >= 4


def test_dashboard_shows_upcoming_fixtures(tmp_path, monkeypatch):
    outputs = tmp_path / "outputs"
    shutil.copytree(ROOT / "outputs", outputs)
    fixture = {
        "match_date": "2026-11-21", "kickoff": "15:00", "home_team": "Arsenal", "away_team": "Chelsea",
        "model_home_prob": 0.5, "model_draw_prob": 0.25, "model_away_prob": 0.25,
        "mkt_home_prob": 0.55, "mkt_draw_prob": 0.25, "mkt_away_prob": 0.2,
        "avg_home_odds": 1.75, "avg_draw_odds": 3.8, "avg_away_odds": 4.8,
        "home_edge": -0.125, "draw_edge": -0.05, "away_edge": 0.2,
    }
    pd.DataFrame([fixture]).to_csv(outputs / "upcoming_predictions.csv", index=False)
    monkeypatch.setenv("DASHBOARD_OUTPUTS", str(outputs))

    app = run_app()
    assert not app.exception
    next_fixtures = app.tabs[0]
    assert not next_fixtures.info  # the "no fixtures" message is gone
    assert "Arsenal v Chelsea" in next_fixtures.dataframe[0].value["match"].tolist()
