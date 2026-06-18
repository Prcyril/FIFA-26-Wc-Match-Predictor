"""
squad_features.py
─────────────────
Squad strength features — the key addition over the PL model.

At club level the team is consistent; in international football,
player availability drives huge variance (injuries, rest management,
squad quality gaps between top and bottom teams).

Reads from:
  data/raw/wc_2026_squads.json  — API-Football squad data

Output columns (suffixed _a or _b):
  top5_league_pct_{a|b}    fraction of squad in top 5 leagues (0-1)
  avg_club_tier_{a|b}      avg club tier (1=elite, 2=strong, 3=mid, 4=lower)
  squad_size_{a|b}         number of players in squad
  squad_depth_{a|b}        proxy: total appearances of squad at club level
  squad_quality_score_{a|b} composite: top5_pct × (4 - avg_tier) normalised
  top5_league_pct_diff     team_a pct minus team_b pct
  avg_club_tier_diff       team_b tier minus team_a tier (positive = team_a is stronger)
  squad_quality_diff       team_a score minus team_b score
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)


def load_squad_data() -> dict:
    """Load cached squad data. Returns empty dict if unavailable."""
    path = Path(config.RAW_DIR) / "wc_2026_squads.json"
    if not path.exists():
        logger.warning("wc_2026_squads.json not found — squad features will use neutral priors")
        return {}
    try:
        return json.loads(path.read_text())
    except Exception as e:
        logger.warning(f"Could not read squad data: {e}")
        return {}


def calc_squad_features(team: str, squad_data: dict | None = None) -> dict:
    """
    Compute squad strength features for a team.

    Returns neutral priors if squad data not available.
    """
    # Neutral priors — mid-table international team
    neutral = {
        "top5_league_pct":    0.30,
        "avg_club_tier":      2.5,
        "squad_size":         23,
        "squad_depth":        500,
        "squad_quality_score": 0.45,
    }

    if squad_data is None:
        squad_data = load_squad_data()

    if not squad_data:
        return neutral

    players = squad_data.get("squads", {}).get(team, [])

    if not players:
        logger.debug(f"No squad data for {team} — using neutral priors")
        return neutral

    top5_count = sum(1 for p in players if p.get("in_top5_league", False))
    tiers      = [p.get("club_tier", 2) for p in players]
    apps       = [max(p.get("appearances") or 0, 0) for p in players]

    top5_pct      = top5_count / len(players)
    avg_tier      = np.mean(tiers) if tiers else 2.5
    total_apps    = sum(apps)

    # Quality score: high top5_pct + low avg_tier = strong squad
    # Normalise to 0-1 range roughly
    quality_score = top5_pct * (4 - avg_tier) / 3   # (4 - tier) inverts so tier 1 = 3

    return {
        "top5_league_pct":    round(top5_pct, 4),
        "avg_club_tier":      round(avg_tier, 4),
        "squad_size":         len(players),
        "squad_depth":        total_apps,
        "squad_quality_score": round(min(quality_score, 1.0), 4),
    }


def get_squad_features(
    team_a: str,
    team_b: str,
    squad_data: dict | None = None,
) -> dict:
    """
    Compute squad features for both teams in a match.
    Returns flat dict with features suffixed _a and _b, plus diffs.
    """
    if squad_data is None:
        squad_data = load_squad_data()

    sq_a = calc_squad_features(team_a, squad_data)
    sq_b = calc_squad_features(team_b, squad_data)

    result = {}
    for key, val in sq_a.items():
        result[f"{key}_a"] = val
    for key, val in sq_b.items():
        result[f"{key}_b"] = val

    # Difference features (positive = team_a advantage)
    result["top5_league_pct_diff"]  = round(sq_a["top5_league_pct"] - sq_b["top5_league_pct"], 4)
    result["avg_club_tier_diff"]    = round(sq_b["avg_club_tier"] - sq_a["avg_club_tier"], 4)  # inverted: lower tier = better
    result["squad_quality_diff"]    = round(sq_a["squad_quality_score"] - sq_b["squad_quality_score"], 4)

    return result


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    squad_data = load_squad_data()

    print("\nSquad feature sanity check\n")

    if not squad_data or not squad_data.get("squads"):
        print("  No squad data loaded — run fetch_squads first (requires API-Football key)")
        print("  Showing neutral priors:\n")
        f = calc_squad_features("Brazil", {})
        for k, v in f.items():
            print(f"    {k}: {v}")
    else:
        teams = list(squad_data.get("squads", {}).keys())[:6]
        for team in teams:
            f = calc_squad_features(team, squad_data)
            print(
                f"  {team:<20} "
                f"top5={f['top5_league_pct']:.0%}  "
                f"tier={f['avg_club_tier']:.1f}  "
                f"quality={f['squad_quality_score']:.2f}  "
                f"n={f['squad_size']}"
            )
