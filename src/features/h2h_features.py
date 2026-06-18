"""
h2h_features.py
───────────────
Head-to-head history features between two teams.

Uses the martj42 dataset which goes back to 1872.
Outputs features from team_a's perspective.

Output columns:
  h2h_matches_total         total matches ever played between the two teams
  h2h_win_rate_a_alltime    team_a win rate (all time)
  h2h_win_rate_a_10yr       team_a win rate (last 10 years)
  h2h_draw_rate_alltime     draw rate (all time)
  h2h_gd_avg_a              avg goal difference per match from team_a perspective
  h2h_goals_scored_avg_a    avg goals scored by team_a per H2H match
  h2h_goals_conceded_avg_a  avg goals conceded by team_a per H2H match
  h2h_competitive_win_rate_a win rate in competitive (non-friendly) H2H matches
  h2h_last_result_a         result of last meeting: 1=win, 0.5=draw, 0=loss
  h2h_last_meeting_days_ago  days since last meeting (recency signal)
  h2h_recent_dominance_a    win rate in last 5 H2H meetings
  h2h_streak_a              current H2H streak: +N = N wins in a row, -N = N losses
"""

import logging
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)


def _get_h2h_matches(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    before_date: pd.Timestamp,
) -> pd.DataFrame:
    """Return all H2H matches between team_a and team_b before a given date."""
    mask = (
        (
            ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
            ((df["home_team"] == team_b) & (df["away_team"] == team_a))
        ) &
        (df["date"] < before_date)
    )
    return df[mask].sort_values("date").copy()


def _result_for_a(row: pd.Series, team_a: str) -> float:
    """Return result from team_a's perspective: 1=win, 0.5=draw, 0=loss."""
    if row["home_team"] == team_a:
        h, a = row["home_score"], row["away_score"]
    else:
        h, a = row["away_score"], row["home_score"]

    if h > a:
        return 1.0
    elif h == a:
        return 0.5
    else:
        return 0.0


def _gd_for_a(row: pd.Series, team_a: str) -> float:
    """Return goal difference from team_a's perspective."""
    if row["home_team"] == team_a:
        return float(row["home_score"]) - float(row["away_score"])
    else:
        return float(row["away_score"]) - float(row["home_score"])


def _goals_scored_a(row: pd.Series, team_a: str) -> float:
    return float(row["home_score"]) if row["home_team"] == team_a else float(row["away_score"])


def _goals_conceded_a(row: pd.Series, team_a: str) -> float:
    return float(row["away_score"]) if row["home_team"] == team_a else float(row["home_score"])


def _compute_streak(results: list[float]) -> int:
    """
    Compute current streak from most recent results.
    Returns +N for N consecutive wins, -N for N consecutive losses, 0 for draw or mixed.
    """
    if not results:
        return 0
    streak = 0
    last = results[-1]
    for r in reversed(results):
        if r == last:
            streak += (1 if last == 1.0 else -1 if last == 0.0 else 0)
        else:
            break
    return streak


def get_h2h_features(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    match_date: pd.Timestamp,
) -> dict:
    """
    Compute head-to-head features between team_a and team_b before match_date.

    All features from team_a's perspective.
    Returns neutral priors when no H2H history exists.
    """
    ten_years_ago = match_date - timedelta(days=365 * 10)

    h2h_all  = _get_h2h_matches(df, team_a, team_b, match_date)
    h2h_10yr = h2h_all[h2h_all["date"] >= ten_years_ago]
    h2h_comp = h2h_all[h2h_all["tournament"] != "Friendly"]

    # Neutral priors
    if len(h2h_all) == 0:
        return {
            "h2h_matches_total":          0,
            "h2h_win_rate_a_alltime":     0.33,
            "h2h_win_rate_a_10yr":        0.33,
            "h2h_draw_rate_alltime":      0.33,
            "h2h_gd_avg_a":              0.0,
            "h2h_goals_scored_avg_a":     1.2,
            "h2h_goals_conceded_avg_a":   1.2,
            "h2h_competitive_win_rate_a": 0.33,
            "h2h_last_result_a":          0.5,
            "h2h_last_meeting_days_ago":  3650,   # 10 years ago as default
            "h2h_recent_dominance_a":     0.33,
            "h2h_streak_a":              0,
        }

    # All-time stats
    results_all = [_result_for_a(row, team_a) for _, row in h2h_all.iterrows()]
    gds_all     = [_gd_for_a(row, team_a) for _, row in h2h_all.iterrows()]
    scored_all  = [_goals_scored_a(row, team_a) for _, row in h2h_all.iterrows()]
    conc_all    = [_goals_conceded_a(row, team_a) for _, row in h2h_all.iterrows()]

    win_rate_all  = sum(1 for r in results_all if r == 1.0) / len(results_all)
    draw_rate_all = sum(1 for r in results_all if r == 0.5) / len(results_all)
    gd_avg        = np.mean(gds_all)
    scored_avg    = np.mean(scored_all)
    conc_avg      = np.mean(conc_all)

    # 10-year stats
    if len(h2h_10yr) > 0:
        results_10yr = [_result_for_a(row, team_a) for _, row in h2h_10yr.iterrows()]
        win_rate_10yr = sum(1 for r in results_10yr if r == 1.0) / len(results_10yr)
    else:
        win_rate_10yr = win_rate_all   # fall back to all-time

    # Competitive-only win rate
    if len(h2h_comp) > 0:
        results_comp = [_result_for_a(row, team_a) for _, row in h2h_comp.iterrows()]
        comp_win_rate = sum(1 for r in results_comp if r == 1.0) / len(results_comp)
    else:
        comp_win_rate = win_rate_all

    # Last meeting
    last_row = h2h_all.iloc[-1]
    last_result = _result_for_a(last_row, team_a)
    days_ago = (match_date - last_row["date"]).days

    # Recent dominance (last 5 H2H)
    last5 = results_all[-5:]
    recent_dom = sum(1 for r in last5 if r == 1.0) / len(last5) if last5 else 0.33

    # Streak
    streak = _compute_streak(results_all)

    return {
        "h2h_matches_total":          len(h2h_all),
        "h2h_win_rate_a_alltime":     round(win_rate_all, 4),
        "h2h_win_rate_a_10yr":        round(win_rate_10yr, 4),
        "h2h_draw_rate_alltime":      round(draw_rate_all, 4),
        "h2h_gd_avg_a":              round(gd_avg, 4),
        "h2h_goals_scored_avg_a":     round(scored_avg, 4),
        "h2h_goals_conceded_avg_a":   round(conc_avg, 4),
        "h2h_competitive_win_rate_a": round(comp_win_rate, 4),
        "h2h_last_result_a":          last_result,
        "h2h_last_meeting_days_ago":  days_ago,
        "h2h_recent_dominance_a":     round(recent_dom, 4),
        "h2h_streak_a":              streak,
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetch_results import fetch_results

    df = fetch_results()
    test_date = pd.Timestamp("2026-06-11")

    test_pairs = [
        ("Brazil", "Argentina"),
        ("England", "Germany"),
        ("France", "Spain"),
        ("Morocco", "France"),
        ("Panama", "Brazil"),
    ]

    print("\nH2H feature sanity check — pre-tournament (June 11 2026)\n")
    for a, b in test_pairs:
        f = get_h2h_features(df, a, b, test_date)
        print(
            f"  {a:<15} vs {b:<15} | "
            f"total={f['h2h_matches_total']:>3}  "
            f"win%={f['h2h_win_rate_a_alltime']:.0%}  "
            f"10yr={f['h2h_win_rate_a_10yr']:.0%}  "
            f"gd={f['h2h_gd_avg_a']:+.1f}  "
            f"streak={f['h2h_streak_a']:+d}"
        )
