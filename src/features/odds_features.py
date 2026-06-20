"""
odds_features.py
────────────────
Bookmaker odds features — carry over from PL model with additions.

Bookmaker odds encode most of what the model is trying to learn.
Used both as features AND as the primary benchmark.

Reads from:
  data/cache/odds_cache.json  — OddsPapi cached odds

Output columns:
  implied_prob_a          normalised implied probability for team_a win
  implied_prob_draw       normalised implied probability for draw
  implied_prob_b          normalised implied probability for team_b win
  vig                     bookmaker margin (overround minus 1)
  pinnacle_prob_a         Pinnacle-specific win probability for team_a (sharpest line)
  pinnacle_prob_draw
  pinnacle_prob_b
  has_pinnacle            1 if Pinnacle odds available
  market_confidence       inverse of spread width (tighter = more confident market)
  bookmakers_count        number of bookmakers pricing the match
  odds_available          1 if any odds data available

Derived (computed after prediction):
  market_disagreement_score  |our_prob - pinnacle_prob|
  flagged_disagreement       1 if disagreement > threshold
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)


def _neutral_odds_features() -> dict:
    """Return neutral features when no odds data available."""
    return {
        "implied_prob_a":     None,
        "implied_prob_draw":  None,
        "implied_prob_b":     None,
        "vig":                None,
        "pinnacle_prob_a":    None,
        "pinnacle_prob_draw": None,
        "pinnacle_prob_b":    None,
        "has_pinnacle":       0,
        "market_confidence":  None,
        "bookmakers_count":   0,
        "odds_available":     0,
    }


def get_odds_features(
    team_a: str,
    team_b: str,
    match_date: str,
    odds_cache: dict | None = None,
) -> dict:
    """
    Retrieve bookmaker odds features for a match.

    Loads from odds cache if not provided.
    Returns neutral features if no odds available (graceful degradation).
    """
    if not config.USE_ODDS_FEATURES:
        return _neutral_odds_features()

    if odds_cache is None:
        cache_path = Path(config.CACHE_DIR) / "odds_cache.json"
        if not cache_path.exists():
            return _neutral_odds_features()
        try:
            odds_cache = json.loads(cache_path.read_text())
        except Exception:
            return _neutral_odds_features()

    # Try both orderings of team names
    key_ab = f"{match_date}_{team_a}_vs_{team_b}"
    key_ba = f"{match_date}_{team_b}_vs_{team_a}"

    entry = odds_cache.get(key_ab) or odds_cache.get(key_ba)

    if not entry:
        logger.debug(f"No odds in cache for {team_a} vs {team_b} on {match_date}")
        return _neutral_odds_features()

    # If entry was stored for the reversed pair, flip probabilities
    reversed_pair = key_ba in odds_cache and key_ab not in odds_cache
    if reversed_pair:
        prob_a    = entry.get("implied_prob_b")
        prob_draw = entry.get("implied_prob_draw")
        prob_b    = entry.get("implied_prob_a")
        pin_a     = entry.get("pinnacle_prob_b")
        pin_draw  = entry.get("pinnacle_prob_draw")
        pin_b     = entry.get("pinnacle_prob_a")
    else:
        prob_a    = entry.get("implied_prob_a")
        prob_draw = entry.get("implied_prob_draw")
        prob_b    = entry.get("implied_prob_b")
        pin_a     = entry.get("pinnacle_prob_a")
        pin_draw  = entry.get("pinnacle_prob_draw")
        pin_b     = entry.get("pinnacle_prob_b")

    return {
        "implied_prob_a":     prob_a,
        "implied_prob_draw":  prob_draw,
        "implied_prob_b":     prob_b,
        "vig":                entry.get("vig"),
        "pinnacle_prob_a":    pin_a,
        "pinnacle_prob_draw": pin_draw,
        "pinnacle_prob_b":    pin_b,
        "has_pinnacle":       int(entry.get("has_pinnacle", False)),
        "market_confidence":  entry.get("market_confidence"),
        "bookmakers_count":   entry.get("bookmakers_count", 0),
        "odds_available":     1,
    }


def compute_market_disagreement(
    our_prob_a: float,
    our_prob_draw: float,
    our_prob_b: float,
    odds_features: dict,
) -> dict:
    """
    Compare our model's probabilities against Pinnacle's sharp line.

    Should be called after prediction, not during feature construction.

    Returns
    -------
    dict with disagreement scores and flag
    """
    if not odds_features.get("has_pinnacle") or odds_features.get("pinnacle_prob_a") is None:
        return {
            "disagreement_a":     None,
            "disagreement_draw":  None,
            "disagreement_b":     None,
            "max_disagreement":   None,
            "flagged_disagreement": False,
        }

    d_a    = abs(our_prob_a - (odds_features["pinnacle_prob_a"] or 0))
    d_draw = abs(our_prob_draw - (odds_features["pinnacle_prob_draw"] or 0))
    d_b    = abs(our_prob_b - (odds_features["pinnacle_prob_b"] or 0))
    max_d  = max(d_a, d_draw, d_b)

    return {
        "disagreement_a":       round(d_a, 4),
        "disagreement_draw":    round(d_draw, 4),
        "disagreement_b":       round(d_b, 4),
        "max_disagreement":     round(max_d, 4),
        "flagged_disagreement": max_d > config.MARKET_DISAGREEMENT_FLAG_THRESHOLD,
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nOdds feature sanity check\n")

    cache_path = Path(config.CACHE_DIR) / "odds_cache.json"
    if not cache_path.exists():
        print("  No odds cache found — run fetch_odds first (requires OddsPapi key)")
        print("  Showing what neutral features look like:")
        f = _neutral_odds_features()
        for k, v in f.items():
            print(f"    {k}: {v}")
    else:
        cache = json.loads(cache_path.read_text()) if cache_path.stat().st_size > 0 else {}
        print(f"  Cached entries: {len(cache)}")
        for key, entry in list(cache.items())[:3]:
            print(f"\n  {key}:")
            print(f"    prob_a={entry.get('implied_prob_a'):.0%}  "
                  f"draw={entry.get('implied_prob_draw'):.0%}  "
                  f"prob_b={entry.get('implied_prob_b'):.0%}  "
                  f"pinnacle={entry.get('has_pinnacle')}  "
                  f"books={entry.get('bookmakers_count')}")
