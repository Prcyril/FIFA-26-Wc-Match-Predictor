"""
elo_features.py
───────────────
ELO rating features — the single most predictive feature class
in international football prediction.

Reads from:
  data/processed/elo_state.json  — live ELO during tournament (updated by updater/elo.py)
  data/raw/elo_seed_values.csv   — pre-tournament seed values (fallback)

Output columns:
  elo_a                  current ELO rating of team_a
  elo_b                  current ELO rating of team_b
  elo_diff               elo_a - elo_b (most predictive single feature)
  elo_diff_abs           abs(elo_diff) — magnitude of mismatch
  elo_win_prob_a         implied win probability from ELO formula
  elo_momentum_a         ELO change over last 6 months (positive = improving)
  elo_momentum_b
  elo_momentum_diff      elo_momentum_a - elo_momentum_b
  elo_tier_a             tier bucket: 1=elite(>2000), 2=strong(1800-2000), 3=mid(1600-1800), 4=lower
  elo_tier_b
"""

import json
import logging
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

_warned_missing_elo: set[str] = set()
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

# ELO tier boundaries
TIER_BOUNDARIES = [(2000, 1), (1800, 2), (1600, 3)]  # (min_elo, tier)


def _elo_tier(elo: float) -> int:
    for min_elo, tier in TIER_BOUNDARIES:
        if elo >= min_elo:
            return tier
    return 4


def _elo_win_prob(elo_a: float, elo_b: float) -> float:
    """Standard ELO expected score formula."""
    return 1 / (1 + 10 ** ((elo_b - elo_a) / 400))


def load_elo_state() -> dict[str, float]:
    """
    Load current ELO ratings. Prefers live state file, falls back to seed values.
    Returns dict: team_name → elo_rating
    """
    live_path = Path(config.PROCESSED_DIR) / "elo_state.json"
    seed_path = Path(config.RAW_DIR) / "elo_seed_values.csv"

    # Try live state first
    if live_path.exists():
        try:
            ratings = json.loads(live_path.read_text())
            if ratings:
                return ratings
        except (json.JSONDecodeError, IOError) as e:
            logger.warning(f"Could not read elo_state.json: {e}")

    # Fall back to seed values
    if seed_path.exists():
        try:
            df = pd.read_csv(seed_path)
            return dict(zip(df["team"], df["elo_rating"].astype(float)))
        except Exception as e:
            logger.warning(f"Could not read elo_seed_values.csv: {e}")

    logger.warning("No ELO data available — returning empty dict")
    return {}


def get_elo(team: str, elo_state: dict[str, float] | None = None) -> float:
    """
    Get ELO rating for a team. Loads state if not provided.
    Returns 1750 (neutral prior) if team not found.
    """
    if elo_state is None:
        elo_state = load_elo_state()
    val = elo_state.get(team)
    if val is None:
        if team not in _warned_missing_elo:
            logger.warning(f"No ELO for '{team}' — using neutral prior 1750")
            _warned_missing_elo.add(team)
        return 1750.0
    return float(val)


def calc_elo_momentum(
    df: pd.DataFrame,
    team: str,
    before_date: pd.Timestamp,
    lookback_months: int = 6,
    elo_state: dict[str, float] | None = None,
) -> float:
    """
    Estimate ELO momentum: simulated ELO change over the last N months.

    Replays recent match results through the ELO formula to compute
    how much a team's ELO would have changed in that period.

    Returns float (positive = improving, negative = declining).
    """
    cutoff = before_date - timedelta(days=30 * lookback_months)

    mask = (
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"] >= cutoff) &
        (df["date"] < before_date)
    )
    recent = df[mask].sort_values("date")

    if len(recent) == 0:
        return 0.0

    # Start from current ELO and replay backwards to get 6mo-ago ELO
    # Simpler: sum of (actual - expected) * K for recent matches
    if elo_state is None:
        elo_state = load_elo_state()

    elo_a = get_elo(team, elo_state)
    total_delta = 0.0

    for _, row in recent.iterrows():
        if row["home_team"] == team:
            opp = row["away_team"]
            scored, conceded = row["home_score"], row["away_score"]
        else:
            opp = row["home_team"]
            scored, conceded = row["away_score"], row["home_score"]

        elo_opp = get_elo(opp, elo_state)
        expected = _elo_win_prob(elo_a, elo_opp)

        if scored > conceded:
            actual = 1.0
        elif scored == conceded:
            actual = 0.5
        else:
            actual = 0.0

        t_weight = config.TOURNAMENT_WEIGHTS.get(row.get("tournament", "Friendly"), 0.5)
        k = config.ELO_K_BASE * t_weight
        delta = k * (actual - expected)
        total_delta += delta

    return round(total_delta, 2)


def get_elo_features(
    df: pd.DataFrame,
    team_a: str,
    team_b: str,
    match_date: pd.Timestamp,
    elo_state: dict[str, float] | None = None,
) -> dict:
    """
    Compute all ELO-based features for a match.

    Parameters
    ----------
    df          : full international results dataframe (for momentum calc)
    team_a      : home/first team (canonical name)
    team_b      : away/second team (canonical name)
    match_date  : date of the match
    elo_state   : pre-loaded ELO dict (loads from disk if None)

    Returns
    -------
    dict of ELO features
    """
    if elo_state is None:
        elo_state = load_elo_state()

    elo_a = get_elo(team_a, elo_state)
    elo_b = get_elo(team_b, elo_state)

    elo_diff     = elo_a - elo_b
    win_prob_a   = _elo_win_prob(elo_a, elo_b)

    momentum_a   = calc_elo_momentum(df, team_a, match_date, elo_state=elo_state)
    momentum_b   = calc_elo_momentum(df, team_b, match_date, elo_state=elo_state)

    return {
        "elo_a":              round(elo_a, 1),
        "elo_b":              round(elo_b, 1),
        "elo_diff":           round(elo_diff, 1),
        "elo_diff_abs":       round(abs(elo_diff), 1),
        "elo_win_prob_a":     round(win_prob_a, 4),
        "elo_momentum_a":     momentum_a,
        "elo_momentum_b":     momentum_b,
        "elo_momentum_diff":  round(momentum_a - momentum_b, 2),
        "elo_tier_a":         _elo_tier(elo_a),
        "elo_tier_b":         _elo_tier(elo_b),
    }


def load_fifa_rankings() -> dict[str, int]:
    """
    Load FIFA rankings from cached CSV.
    Returns dict: team_name → rank (lower = better)
    """
    path = Path(config.RAW_DIR) / "fifa_rankings.csv"
    if not path.exists():
        logger.warning("fifa_rankings.csv not found — FIFA rank features unavailable")
        return {}
    try:
        df = pd.read_csv(path)
        # Expect columns: team, rank
        return dict(zip(df["team"], df["rank"].astype(int)))
    except Exception as e:
        logger.warning(f"Could not read fifa_rankings.csv: {e}")
        return {}


def get_fifa_rank_features(team_a: str, team_b: str) -> dict:
    """
    FIFA ranking difference features.
    Returns neutral values if rankings not available.
    """
    rankings = load_fifa_rankings()

    rank_a = rankings.get(team_a, 50)   # neutral prior = 50th
    rank_b = rankings.get(team_b, 50)

    # Invert: higher rank number = weaker team
    # rank_diff positive = team_a is ranked higher (lower number = better)
    rank_diff = rank_b - rank_a   # positive means team_a is better ranked

    return {
        "fifa_rank_a":    rank_a,
        "fifa_rank_b":    rank_b,
        "fifa_rank_diff": rank_diff,
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetch_results import fetch_results

    df = fetch_results()
    test_date = pd.Timestamp("2026-06-11")
    elo_state = load_elo_state()

    print("\nELO feature sanity check — pre-tournament (June 11 2026)\n")

    if elo_state:
        top10 = sorted(elo_state.items(), key=lambda x: -x[1])[:10]
        print("Top 10 ELO ratings:")
        for team, elo in top10:
            print(f"  {team:<20} {elo:.0f}  (tier {_elo_tier(elo)})")
        print()
    else:
        print("  No ELO state loaded — run fetch_elo_seed first")

    test_pairs = [
        ("Brazil", "France"),
        ("Argentina", "Morocco"),
        ("England", "Panama"),
        ("Spain", "Germany"),
    ]

    print("ELO features for test matches:")
    for a, b in test_pairs:
        f = get_elo_features(df, a, b, test_date, elo_state)
        print(
            f"  {a:<15} vs {b:<15} | "
            f"diff={f['elo_diff']:+.0f}  "
            f"win_prob={f['elo_win_prob_a']:.0%}  "
            f"mom_a={f['elo_momentum_a']:+.1f}  "
            f"mom_b={f['elo_momentum_b']:+.1f}"
        )
