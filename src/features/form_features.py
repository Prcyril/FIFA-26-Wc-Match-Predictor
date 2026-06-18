"""
form_features.py
────────────────
Rolling form features for international teams.

Key differences from PL model:
  - Window = 10 matches (not 6) — teams play ~10 games/year
  - Friendly matches weighted at 0.4x (not full weight)
  - Tournament weighting applied (WC > qualifiers > friendlies)
  - Time-decayed form using exponential decay
  - Separate home/away/neutral form splits

Output columns (per team, suffixed _a or _b):
  form_pts_avg_{a|b}          weighted points avg (last 10)
  form_pts_avg_decay_{a|b}    exponentially decayed points avg
  goals_scored_avg_{a|b}      goals scored avg (last 10)
  goals_conceded_avg_{a|b}    goals conceded avg (last 10)
  win_rate_{a|b}              win rate (last 10, weighted)
  draw_rate_{a|b}             draw rate
  loss_rate_{a|b}             loss rate
  clean_sheet_rate_{a|b}      clean sheet rate
  failed_to_score_rate_{a|b}  failed to score rate
  form_trend_{a|b}            last-5 avg minus last-10 avg (momentum)
  form_pts_avg_5_{a|b}        weighted points avg (last 5, for trend)
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)


def _get_team_matches(df: pd.DataFrame, team: str, before_date: pd.Timestamp) -> pd.DataFrame:
    """Return all matches for a team before a given date, sorted chronologically."""
    mask = (
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"] < before_date)
    )
    return df[mask].sort_values("date").copy()


def _match_points(row: pd.Series, team: str) -> float:
    """Return points earned by team in a match (3/1/0)."""
    if row["home_team"] == team:
        if row["home_score"] > row["away_score"]:
            return 3.0
        elif row["home_score"] == row["away_score"]:
            return 1.0
        else:
            return 0.0
    else:
        if row["away_score"] > row["home_score"]:
            return 3.0
        elif row["home_score"] == row["away_score"]:
            return 1.0
        else:
            return 0.0


def _match_goals_scored(row: pd.Series, team: str) -> float:
    return float(row["home_score"]) if row["home_team"] == team else float(row["away_score"])


def _match_goals_conceded(row: pd.Series, team: str) -> float:
    return float(row["away_score"]) if row["home_team"] == team else float(row["home_score"])


def _match_weight(tournament: str) -> float:
    """Return tournament importance weight for a match."""
    return config.TOURNAMENT_WEIGHTS.get(tournament, 0.5)


def calc_form(
    df: pd.DataFrame,
    team: str,
    before_date: pd.Timestamp,
    n: int = None,
    decay_lambda: float = None,
) -> dict:
    """
    Compute all form features for a team before a given date.

    Parameters
    ----------
    df          : full international results dataframe
    team        : canonical team name
    before_date : compute form using matches before this date
    n           : rolling window size (default from config)
    decay_lambda: exponential decay rate (default from config)

    Returns
    -------
    dict of form features (all numeric, NaN-safe)
    """
    n = n or config.FORM_WINDOW
    decay_lambda = decay_lambda or config.FORM_DECAY_LAMBDA

    team_matches = _get_team_matches(df, team, before_date)

    # Neutral prior — returned when team has no history
    neutral = {
        "form_pts_avg":          1.0,   # 1 point average = roughly draw rate
        "form_pts_avg_decay":    1.0,
        "form_pts_avg_5":        1.0,
        "goals_scored_avg":      1.2,
        "goals_conceded_avg":    1.2,
        "win_rate":              0.33,
        "draw_rate":             0.33,
        "loss_rate":             0.33,
        "clean_sheet_rate":      0.25,
        "failed_to_score_rate":  0.25,
        "form_trend":            0.0,
        "matches_played":        0,
    }

    if len(team_matches) == 0:
        return neutral

    # Take last n matches
    last_n = team_matches.tail(n)
    last_5 = team_matches.tail(5)

    # ── Per-match stats ───────────────────────────────────────────────────────
    records = []
    for _, row in last_n.iterrows():
        tournament = row.get("tournament", "Friendly")
        t_weight   = _match_weight(tournament)
        pts        = _match_points(row, team)
        scored     = _match_goals_scored(row, team)
        conceded   = _match_goals_conceded(row, team)

        # Time decay: more recent matches weighted higher
        days_ago   = (before_date - row["date"]).days
        time_w     = np.exp(-decay_lambda * days_ago / 365)

        records.append({
            "pts":       pts,
            "t_weight":  t_weight,
            "time_w":    time_w,
            "scored":    scored,
            "conceded":  conceded,
            "win":       float(pts == 3),
            "draw":      float(pts == 1),
            "loss":      float(pts == 0),
            "cs":        float(conceded == 0),
            "fts":       float(scored == 0),
        })

    if not records:
        return neutral

    rec_df = pd.DataFrame(records)

    # Weighted points average (tournament weight only)
    tw_sum = rec_df["t_weight"].sum()
    if tw_sum == 0:
        tw_sum = 1.0

    form_pts_avg     = (rec_df["pts"] * rec_df["t_weight"]).sum() / tw_sum
    win_rate         = (rec_df["win"] * rec_df["t_weight"]).sum() / tw_sum
    draw_rate        = (rec_df["draw"] * rec_df["t_weight"]).sum() / tw_sum
    loss_rate        = (rec_df["loss"] * rec_df["t_weight"]).sum() / tw_sum
    goals_scored_avg = rec_df["scored"].mean()
    goals_conc_avg   = rec_df["conceded"].mean()
    cs_rate          = rec_df["cs"].mean()
    fts_rate         = rec_df["fts"].mean()

    # Time-decayed points average (tournament weight × time weight)
    combined_w = rec_df["t_weight"] * rec_df["time_w"]
    cw_sum = combined_w.sum()
    form_pts_decay = (rec_df["pts"] * combined_w).sum() / cw_sum if cw_sum > 0 else form_pts_avg

    # Last-5 form for trend
    if len(last_5) > 0:
        recs5 = []
        for _, row in last_5.iterrows():
            tw5 = _match_weight(row.get("tournament", "Friendly"))
            recs5.append({"pts": _match_points(row, team), "tw": tw5})
        df5 = pd.DataFrame(recs5)
        tw5_sum = df5["tw"].sum()
        form_5 = (df5["pts"] * df5["tw"]).sum() / tw5_sum if tw5_sum > 0 else form_pts_avg
    else:
        form_5 = form_pts_avg

    form_trend = form_5 - form_pts_avg  # positive = improving, negative = declining

    return {
        "form_pts_avg":          round(form_pts_avg, 4),
        "form_pts_avg_decay":    round(form_pts_decay, 4),
        "form_pts_avg_5":        round(form_5, 4),
        "goals_scored_avg":      round(goals_scored_avg, 4),
        "goals_conceded_avg":    round(goals_conc_avg, 4),
        "win_rate":              round(win_rate, 4),
        "draw_rate":             round(draw_rate, 4),
        "loss_rate":             round(loss_rate, 4),
        "clean_sheet_rate":      round(cs_rate, 4),
        "failed_to_score_rate":  round(fts_rate, 4),
        "form_trend":            round(form_trend, 4),
        "matches_played":        len(last_n),
    }


def get_form_features(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    match_date: pd.Timestamp,
) -> dict:
    """
    Compute form features for both teams in a match.

    Returns flat dict with all features suffixed _a and _b.
    """
    form_a = calc_form(df, team_a, match_date)
    form_b = calc_form(df, team_b, match_date)

    result = {}
    for key, val in form_a.items():
        result[f"{key}_a"] = val
    for key, val in form_b.items():
        result[f"{key}_b"] = val

    # Derived difference features (a perspective)
    result["form_pts_diff"]     = form_a["form_pts_avg"] - form_b["form_pts_avg"]
    result["form_decay_diff"]   = form_a["form_pts_avg_decay"] - form_b["form_pts_avg_decay"]
    result["goals_diff"]        = form_a["goals_scored_avg"] - form_b["goals_scored_avg"]
    result["conceded_diff"]     = form_a["goals_conceded_avg"] - form_b["goals_conceded_avg"]

    return result


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetch_results import fetch_results

    df = fetch_results()
    test_date = pd.Timestamp("2026-06-11")

    print("\nForm feature sanity check — pre-tournament (June 11 2026)\n")
    teams = ["Brazil", "France", "Argentina", "England", "Morocco", "Panama"]

    for team in teams:
        f = calc_form(df, team, test_date)
        print(
            f"  {team:<15} "
            f"pts={f['form_pts_avg']:.2f}  "
            f"W={f['win_rate']:.0%}  "
            f"GS={f['goals_scored_avg']:.1f}  "
            f"GC={f['goals_conceded_avg']:.1f}  "
            f"trend={f['form_trend']:+.2f}  "
            f"n={f['matches_played']}"
        )

    print("\nForm features for Brazil vs France:")
    features = get_form_features(df, "Brazil", "France", test_date)
    for k, v in sorted(features.items()):
        print(f"  {k:<35} {v}")
