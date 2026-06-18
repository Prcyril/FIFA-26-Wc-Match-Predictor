"""
confederation_features.py
──────────────────────────
Confederation and historical World Cup performance features.

These are structural quality signals — UEFA and CONMEBOL teams
have historically dominated the World Cup, and this should be
encoded explicitly rather than leaving it to the model to learn
from limited data.

Output columns:
  confederation_a           string label (UEFA/CONMEBOL/CONCACAF/CAF/AFC/OFC)
  confederation_b
  confed_rank_a             confederation quality rank (1=UEFA/CONMEBOL, 2=CAF/AFC, 3=CONCACAF/OFC)
  confed_rank_b
  confed_rank_diff          confed_rank_b - confed_rank_a (positive = team_a has stronger confed)
  same_confederation        1 if both teams from same confederation
  historical_wc_avg_round_a avg round reached in last 4 WCs (0=group, 1=R32, 2=R16, 3=QF, 4=SF, 5=final, 6=winner)
  historical_wc_avg_round_b
  wc_experience_diff        historical_wc_avg_round_a - historical_wc_avg_round_b
  style_index_a             attacking style index (goals scored / games, historical)
  style_index_b
  defensive_index_a         defensive style index (goals conceded / games, historical)
  defensive_index_b
  shootout_win_rate_a       historical penalty shootout win rate
  shootout_win_rate_b
  shootout_experience_a     number of shootouts faced historically
  shootout_experience_b
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

# Confederation quality rank (lower = stronger)
CONFEDERATION_RANK = {
    "UEFA":      1,
    "CONMEBOL":  1,
    "CAF":       2,
    "AFC":       2,
    "CONCACAF":  3,
    "OFC":       4,
}

# From venue_features.py — duplicated here to avoid circular import
TEAM_CONFEDERATION = {
    "United States": "CONCACAF", "Mexico": "CONCACAF", "Canada": "CONCACAF",
    "Costa Rica": "CONCACAF", "Panama": "CONCACAF", "Honduras": "CONCACAF",
    "Jamaica": "CONCACAF", "El Salvador": "CONCACAF", "Guatemala": "CONCACAF",
    "Cuba": "CONCACAF", "Haiti": "CONCACAF", "Trinidad and Tobago": "CONCACAF",
    "Curaçao": "CONCACAF",
    "Brazil": "CONMEBOL", "Argentina": "CONMEBOL", "Colombia": "CONMEBOL",
    "Uruguay": "CONMEBOL", "Ecuador": "CONMEBOL", "Venezuela": "CONMEBOL",
    "Paraguay": "CONMEBOL", "Peru": "CONMEBOL", "Chile": "CONMEBOL",
    "Bolivia": "CONMEBOL",
    "France": "UEFA", "Germany": "UEFA", "Spain": "UEFA", "England": "UEFA",
    "Portugal": "UEFA", "Netherlands": "UEFA", "Belgium": "UEFA", "Italy": "UEFA",
    "Switzerland": "UEFA", "Croatia": "UEFA", "Serbia": "UEFA", "Denmark": "UEFA",
    "Austria": "UEFA", "Poland": "UEFA", "Czech Republic": "UEFA",
    "Slovakia": "UEFA", "Hungary": "UEFA", "Scotland": "UEFA", "Wales": "UEFA",
    "Ukraine": "UEFA", "Turkey": "UEFA", "Greece": "UEFA", "Sweden": "UEFA",
    "Norway": "UEFA", "Romania": "UEFA", "Albania": "UEFA", "Georgia": "UEFA",
    "Slovenia": "UEFA",
    "Morocco": "CAF", "Senegal": "CAF", "Nigeria": "CAF", "Côte d'Ivoire": "CAF",
    "Ghana": "CAF", "Egypt": "CAF", "South Africa": "CAF", "Algeria": "CAF",
    "Tunisia": "CAF", "Cameroon": "CAF", "Democratic Republic of Congo": "CAF",
    "Mali": "CAF", "Guinea": "CAF",
    "Japan": "AFC", "South Korea": "AFC", "Iran": "AFC", "Saudi Arabia": "AFC",
    "Australia": "AFC", "Qatar": "AFC", "Uzbekistan": "AFC", "Jordan": "AFC",
    "Iraq": "AFC", "Bahrain": "AFC", "China": "AFC", "Indonesia": "AFC",
    "Vietnam": "AFC", "Syria": "AFC", "Palestine": "AFC", "Lebanon": "AFC",
    "New Zealand": "OFC", "Fiji": "OFC",
}

# Historical World Cup performance: avg round reached (2010, 2014, 2018, 2022)
# 0=group stage exit, 1=R16/R32, 2=QF, 3=SF, 4=Final, 5=Winner
# Note: 2026 uses R32 instead of R16 as first knockout round
HISTORICAL_WC_PERFORMANCE = {
    "Brazil":           4.5,   # consistent SF/Final contender
    "Germany":          4.0,
    "Argentina":        5.0,   # won 2022
    "France":           4.5,   # won 2018, Final 2022
    "Spain":            3.0,   # QF recent years
    "England":          3.5,   # SF 2018, QF 2022
    "Netherlands":      3.0,
    "Portugal":         3.0,
    "Belgium":          3.0,
    "Croatia":          4.0,   # Final 2018, SF 2022
    "Uruguay":          3.0,
    "Colombia":         2.0,
    "Mexico":           2.0,
    "Japan":            2.0,
    "South Korea":      1.5,
    "Morocco":          2.5,   # SF 2022 — historic
    "Senegal":          1.5,
    "Ghana":            1.0,
    "Cameroon":         0.5,
    "Nigeria":          1.5,
    "Australia":        1.0,
    "Iran":             0.5,
    "Saudi Arabia":     1.0,
    "Ecuador":          1.0,
    "United States":    1.5,
    "Poland":           1.0,
    "Denmark":          1.5,
    "Switzerland":      2.0,
    "Serbia":           0.5,
    "Tunisia":          0.5,
    "Egypt":            0.5,
    "Qatar":            0.0,
    "Canada":           0.0,   # missed last few WCs
    "Costa Rica":       2.0,   # QF 2014
    "Panama":           0.0,
    "Algeria":          1.0,
    "Côte d'Ivoire":    1.0,
    "South Africa":     1.0,
    "New Zealand":      0.5,
    "Honduras":         0.0,
    "Slovakia":         1.0,
    "Slovenia":         0.5,
}


def get_wc_history(team: str) -> float:
    """Return historical WC performance score. Default 0.5 for teams with sparse history."""
    return HISTORICAL_WC_PERFORMANCE.get(team, 0.5)


def get_confederation(team: str) -> str:
    """Return team confederation label."""
    return TEAM_CONFEDERATION.get(team, "UEFA")


def calc_style_indices(
    df: pd.DataFrame,
    team: str,
    before_date: pd.Timestamp,
    n_years: int = 8,
) -> dict:
    """
    Compute historical style indices from match data.

    style_index:     goals scored per game (higher = more attacking)
    defensive_index: goals conceded per game (lower = more defensive)
    """
    cutoff = before_date - pd.Timedelta(days=365 * n_years)
    mask = (
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"] >= cutoff) &
        (df["date"] < before_date) &
        (df["tournament"] != "Friendly")   # competitive only
    )
    team_matches = df[mask]

    if len(team_matches) == 0:
        return {"style_index": 1.3, "defensive_index": 1.3}

    scored    = []
    conceded  = []
    for _, row in team_matches.iterrows():
        if row["home_team"] == team:
            scored.append(float(row["home_score"]))
            conceded.append(float(row["away_score"]))
        else:
            scored.append(float(row["away_score"]))
            conceded.append(float(row["home_score"]))

    return {
        "style_index":    round(np.mean(scored), 3) if scored else 1.3,
        "defensive_index": round(np.mean(conceded), 3) if conceded else 1.3,
    }


def calc_shootout_record(
    shootouts_df: pd.DataFrame,
    team: str,
) -> dict:
    """Compute historical penalty shootout win rate for a team."""
    mask = (
        (shootouts_df["home_team"] == team) |
        (shootouts_df["away_team"] == team)
    )
    team_shootouts = shootouts_df[mask]

    if len(team_shootouts) == 0:
        return {"shootout_win_rate": 0.5, "shootout_experience": 0}

    wins = (team_shootouts["winner"] == team).sum()
    return {
        "shootout_win_rate":  round(wins / len(team_shootouts), 4),
        "shootout_experience": len(team_shootouts),
    }


def get_confederation_features(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    team_a: str,
    team_b: str,
    match_date: pd.Timestamp,
) -> dict:
    """
    Compute all confederation and historical WC features for a match.

    Returns flat dict with features for both teams plus diffs.
    """
    confed_a = get_confederation(team_a)
    confed_b = get_confederation(team_b)
    rank_a   = CONFEDERATION_RANK.get(confed_a, 3)
    rank_b   = CONFEDERATION_RANK.get(confed_b, 3)

    wc_hist_a = get_wc_history(team_a)
    wc_hist_b = get_wc_history(team_b)

    style_a   = calc_style_indices(df, team_a, match_date)
    style_b   = calc_style_indices(df, team_b, match_date)

    shootout_a = calc_shootout_record(shootouts_df, team_a)
    shootout_b = calc_shootout_record(shootouts_df, team_b)

    return {
        # Confederation
        "confederation_a":           confed_a,
        "confederation_b":           confed_b,
        "confed_rank_a":             rank_a,
        "confed_rank_b":             rank_b,
        "confed_rank_diff":          rank_b - rank_a,    # positive = team_a stronger confed
        "same_confederation":        int(confed_a == confed_b),

        # WC history
        "historical_wc_avg_round_a": wc_hist_a,
        "historical_wc_avg_round_b": wc_hist_b,
        "wc_experience_diff":        round(wc_hist_a - wc_hist_b, 2),

        # Style
        "style_index_a":             style_a["style_index"],
        "style_index_b":             style_b["style_index"],
        "defensive_index_a":         style_a["defensive_index"],
        "defensive_index_b":         style_b["defensive_index"],
        "style_diff":                round(style_a["style_index"] - style_b["style_index"], 3),

        # Shootout (used by shootout sub-model)
        "shootout_win_rate_a":       shootout_a["shootout_win_rate"],
        "shootout_win_rate_b":       shootout_b["shootout_win_rate"],
        "shootout_experience_a":     shootout_a["shootout_experience"],
        "shootout_experience_b":     shootout_b["shootout_experience"],
        "shootout_win_rate_diff":    round(
            shootout_a["shootout_win_rate"] - shootout_b["shootout_win_rate"], 4
        ),
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetch_results import fetch_results, fetch_shootouts

    df         = fetch_results()
    shootouts  = fetch_shootouts()
    test_date  = pd.Timestamp("2026-06-11")

    print("\nConfederation feature sanity check — pre-tournament (June 11 2026)\n")

    test_pairs = [
        ("Brazil", "Morocco"),
        ("France", "Panama"),
        ("Germany", "South Korea"),
        ("Argentina", "Saudi Arabia"),
    ]

    for a, b in test_pairs:
        f = get_confederation_features(df, shootouts, a, b, test_date)
        print(
            f"  {a:<15} vs {b:<15} | "
            f"confed={f['confederation_a']}/{f['confederation_b']}  "
            f"wc_hist={f['historical_wc_avg_round_a']:.1f}/{f['historical_wc_avg_round_b']:.1f}  "
            f"style={f['style_index_a']:.1f}/{f['style_index_b']:.1f}  "
            f"shootout={f['shootout_win_rate_a']:.0%}/{f['shootout_win_rate_b']:.0%}"
        )
