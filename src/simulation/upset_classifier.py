"""
simulation/upset_classifier.py
───────────────────────────────
Classifies completed match results as expected, lucky upset, or real upset.

From PLAN.md §6 — the two types of upset require completely different
model responses:

  Type A (lucky) : Favourite dominated on xG but lost to a fluke goal.
                   → Small ELO update, note variance, don't overreact.

  Type B (real)  : Underdog actually outplayed the favourite on xG.
                   → Hard ELO update, recalibrate team strength significantly.

Classification logic:
  1. Was the underdog (by ELO/odds) the actual winner?
  2. Did xG support the underdog?  (xG margin > 0.3 in underdog's favour)
  3. If yes → real_upset.  If no → lucky_upset.

Outputs feed directly into elo.py (K-factor multiplier) and
recalibrator.py (weight of evidence).
"""

import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.features.elo_features import load_elo_state, _elo_win_prob

logger = logging.getLogger(__name__)

# xG margin threshold to classify as "xG-supported"
XG_SUPPORT_THRESHOLD = 0.3

# ELO surprise threshold — how surprising was the result?
SURPRISE_MILD  = 0.20
SURPRISE_MAJOR = 0.40


def classify_result(
    home_team: str,
    away_team: str,
    home_score: int,
    away_score: int,
    home_xg: float | None = None,
    away_xg: float | None = None,
    home_odds: float | None = None,
    away_odds: float | None = None,
    elo_state: dict | None = None,
) -> dict:
    """
    Classify a completed match result.

    Parameters
    ----------
    home_team, away_team : canonical team names
    home_score, away_score : final score
    home_xg, away_xg : expected goals (None if unavailable)
    home_odds, away_odds : decimal odds pre-match (None if unavailable)
    elo_state : current ELO ratings (loads from file if None)

    Returns
    -------
    dict with:
        classification   : 'expected_result' | 'lucky_upset' | 'real_upset'
        upset_type       : None | 'A_lucky' | 'B_real'
        surprise_level   : 'none' | 'mild' | 'major'
        winner           : winning team name (or 'draw')
        expected_winner  : who was expected to win (by ELO)
        elo_surprise     : |actual - expected| from ELO formula
        xg_supported     : bool — did xG back the result?
        xg_margin        : home_xg - away_xg (positive = home dominated)
        update_strength  : 'normal' | 'amplified' — for ELO K-factor
    """
    if elo_state is None:
        elo_state = load_elo_state()

    elo_home = elo_state.get(home_team, 1750.0)
    elo_away = elo_state.get(away_team, 1750.0)

    # Expected home win probability from ELO
    expected_home_win_prob = _elo_win_prob(elo_home, elo_away)

    # Actual result (from home team perspective)
    if home_score > away_score:
        actual       = 1.0
        winner       = home_team
        loser        = away_team
    elif home_score < away_score:
        actual       = 0.0
        winner       = away_team
        loser        = home_team
    else:
        actual       = 0.5
        winner       = "draw"
        loser        = None

    # ELO surprise magnitude
    elo_surprise = abs(actual - expected_home_win_prob)

    # Who was expected to win?
    if expected_home_win_prob >= 0.50:
        expected_winner = home_team
    elif expected_home_win_prob <= 0.40:
        expected_winner = away_team
    else:
        expected_winner = "toss"

    # Was the underdog the winner?
    underdog_won = (
        winner != "draw" and
        winner != expected_winner and
        expected_winner != "toss"
    )

    # xG analysis
    xg_margin = None
    xg_supported = None
    if home_xg is not None and away_xg is not None:
        xg_margin = home_xg - away_xg  # positive = home dominated
        if winner == home_team:
            # Home won — was it backed by xG?
            xg_supported = xg_margin > XG_SUPPORT_THRESHOLD
        elif winner == away_team:
            # Away won — was it backed by xG?
            xg_supported = xg_margin < -XG_SUPPORT_THRESHOLD
        else:
            xg_supported = True  # draws are always somewhat expected

    # Odds-based surprise check (alternative to xG when available)
    odds_surprise = None
    if home_odds is not None and away_odds is not None:
        try:
            implied_home = 1 / home_odds
            implied_away = 1 / away_odds
            total = implied_home + implied_away
            implied_home /= total
            if winner == away_team:
                odds_surprise = implied_home > 0.60  # big favourite lost
            elif winner == home_team:
                odds_surprise = (1 - implied_home) > 0.60
        except (ZeroDivisionError, TypeError):
            pass

    # Classify
    if not underdog_won:
        classification = "expected_result"
        upset_type     = None
        update_strength = "normal"
    else:
        # Use xG to determine if lucky or real
        if xg_supported is True:
            classification  = "real_upset"
            upset_type      = "B_real"
            update_strength = "amplified"
        elif xg_supported is False:
            classification  = "lucky_upset"
            upset_type      = "A_lucky"
            update_strength = "normal"
        else:
            # No xG available — use ELO surprise magnitude to decide
            if elo_surprise > SURPRISE_MAJOR:
                classification  = "real_upset"    # huge surprise → treat as real
                upset_type      = "B_real"
                update_strength = "amplified"
            else:
                classification  = "lucky_upset"   # mild surprise → conservative
                upset_type      = "A_lucky"
                update_strength = "normal"

    # Surprise level label
    if elo_surprise < SURPRISE_MILD:
        surprise_level = "none"
    elif elo_surprise < SURPRISE_MAJOR:
        surprise_level = "mild"
    else:
        surprise_level = "major"

    result = {
        "home_team":          home_team,
        "away_team":          away_team,
        "home_score":         home_score,
        "away_score":         away_score,
        "winner":             winner,
        "expected_winner":    expected_winner,
        "classification":     classification,
        "upset_type":         upset_type,
        "surprise_level":     surprise_level,
        "elo_surprise":       round(elo_surprise, 4),
        "elo_home":           elo_home,
        "elo_away":           elo_away,
        "xg_margin":          round(xg_margin, 3) if xg_margin is not None else None,
        "xg_supported":       xg_supported,
        "update_strength":    update_strength,
    }

    if classification != "expected_result":
        logger.info(
            f"{'⚠ ' if upset_type == 'B_real' else '~ '}"
            f"{classification.upper()}: {winner} beat {loser}  "
            f"(ELO surprise={elo_surprise:.2f}, xG={'supported' if xg_supported else 'unsupported' if xg_supported is False else 'unknown'})"
        )

    return result


def classify_matchday(
    results: list[dict],
    xg_cache: dict | None = None,
    odds_cache: dict | None = None,
    elo_state: dict | None = None,
) -> list[dict]:
    """
    Classify all results from a matchday.

    Parameters
    ----------
    results    : list of match result dicts from fetch_fixtures
    xg_cache   : optional dict keyed by fixture_id → {home_xg, away_xg}
    odds_cache : optional dict of cached odds
    elo_state  : current ELO state (loads from file if None)

    Returns
    -------
    List of classification dicts, one per match.
    """
    if elo_state is None:
        elo_state = load_elo_state()

    classifications = []
    for match in results:
        home_team  = match.get("home_team", "")
        away_team  = match.get("away_team", "")
        home_score = match.get("home_score")
        away_score = match.get("away_score")
        fixture_id = match.get("match_id")

        if not home_team or not away_team or home_score is None or away_score is None:
            continue

        # Pull xG from cache if available
        home_xg = away_xg = None
        if xg_cache and fixture_id:
            xg = xg_cache.get(str(fixture_id), {})
            home_xg = xg.get("home_xg")
            away_xg = xg.get("away_xg")

        # Pull odds from cache if available
        home_odds = away_odds = None
        if odds_cache:
            date_str = match.get("date", "")
            key = f"{date_str}_{home_team}_vs_{away_team}"
            entry = odds_cache.get(key, {})
            # Convert implied prob back to approximate odds
            p_home = entry.get("implied_prob_a")
            p_away = entry.get("implied_prob_b")
            if p_home and p_away:
                home_odds = 1 / p_home
                away_odds = 1 / p_away

        clf = classify_result(
            home_team, away_team,
            int(home_score), int(away_score),
            home_xg, away_xg,
            home_odds, away_odds,
            elo_state,
        )
        classifications.append(clf)

    upsets = [c for c in classifications if c["classification"] != "expected_result"]
    real   = [c for c in upsets if c["upset_type"] == "B_real"]
    logger.info(
        f"Matchday classification: {len(classifications)} matches, "
        f"{len(upsets)} upsets ({len(real)} real)"
    )
    return classifications


def summarise_tournament_upsets(classifications: list[dict]) -> dict:
    """
    Aggregate upset statistics across all classified results.

    Returns dict with counts and lists for reporting.
    """
    expected = [c for c in classifications if c["classification"] == "expected_result"]
    lucky    = [c for c in classifications if c["classification"] == "lucky_upset"]
    real     = [c for c in classifications if c["classification"] == "real_upset"]

    return {
        "total_matches":     len(classifications),
        "expected_results":  len(expected),
        "lucky_upsets":      len(lucky),
        "real_upsets":       len(real),
        "upset_rate":        round((len(lucky) + len(real)) / max(len(classifications), 1), 3),
        "real_upset_rate":   round(len(real) / max(len(classifications), 1), 3),
        "biggest_surprise":  max(classifications, key=lambda c: c["elo_surprise"], default={}).get("elo_surprise", 0),
        "real_upset_matches": [
            f"{c['winner']} beat {c['away_team'] if c['winner'] == c['home_team'] else c['home_team']}"
            for c in real
        ],
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nUpset classifier sanity check\n")

    # Test cases from real WC history
    test_cases = [
        # (home, away, hs, as, home_xg, away_xg, label)
        ("Spain",   "Morocco", 0, 0, 1.8, 0.6, "WC 2022 Group — Morocco holds Spain"),
        ("Brazil",  "Cameroon", 0, 1, 2.4, 0.5, "WC 2022 Group — Lucky upset (Brazil rotation)"),
        ("Germany", "Japan",  1, 2, 2.2, 0.8, "WC 2022 Group — Real upset? Germany dominated xG"),
        ("Saudi Arabia", "Argentina", 2, 1, 0.6, 2.8, "WC 2022 — Lucky upset (Argentina dominated)"),
        ("France",  "England", 2, 1, 2.1, 1.8, "WC 2022 QF — Expected result"),
    ]

    elo_state = {
        "Spain": 2050, "Morocco": 1900,
        "Brazil": 2100, "Cameroon": 1750,
        "Germany": 2000, "Japan": 1900,
        "Saudi Arabia": 1820, "Argentina": 2100,
        "France": 2100, "England": 2000,
    }

    for home, away, hs, as_, hxg, axg, label in test_cases:
        clf = classify_result(home, away, hs, as_, hxg, axg, elo_state=elo_state)
        print(f"  {label}")
        print(
            f"    → {clf['classification'].upper()}  "
            f"(ELO surprise={clf['elo_surprise']:.2f}, "
            f"xG={hxg:.1f}v{axg:.1f}, "
            f"xG_supported={clf['xg_supported']})\n"
        )
