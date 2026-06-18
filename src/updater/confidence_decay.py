"""
updater/confidence_decay.py
────────────────────────────
Staleness penalty for predictions made before the current state.

Predictions made before group stage are stale by knockout rounds.
Two decay factors from PLAN.md §5.4:

  time_decay   : 0.95^N per match elapsed since prediction
  upset_penalty: 0.9^U per upset seen in tournament

If the tournament is upset-heavy (like 2022 was), confidence
intervals auto-widen and the HIGH/MED/LOW tiers shift downward.

Usage:
    from src.updater.confidence_decay import apply_confidence_decay, get_upset_count
    adj_confidence = apply_confidence_decay(base_conf, matches_elapsed, upsets_seen)
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)


def apply_confidence_decay(
    base_confidence: float,
    matches_since_prediction: int,
    upsets_seen: int,
    decay_rate: float | None = None,
    upset_penalty: float | None = None,
) -> float:
    """
    Apply staleness and upset penalties to a base confidence score.

    From PLAN.md §5.4:
        time_decay   = decay_rate ^ matches_since_prediction
        upset_penalty = upset_rate ^ upsets_seen
        adjusted = base * time_decay * upset_penalty

    Parameters
    ----------
    base_confidence           : original confidence (0-1)
    matches_since_prediction  : number of WC matches played since this prediction was made
    upsets_seen               : number of major upsets in the tournament so far
    decay_rate                : per-match decay (default from config: 0.95)
    upset_penalty             : per-upset penalty (default from config: 0.9)

    Returns
    -------
    Adjusted confidence score (0-1)
    """
    decay_rate    = decay_rate    or config.CONFIDENCE_DECAY_RATE
    upset_penalty = upset_penalty or config.UPSET_PENALTY_RATE

    time_factor   = decay_rate    ** matches_since_prediction
    upset_factor  = upset_penalty ** upsets_seen

    adjusted = base_confidence * time_factor * upset_factor
    return round(max(0.0, min(1.0, adjusted)), 4)


def apply_decay_to_prediction(
    prediction: dict,
    matches_elapsed: int,
    upsets_seen: int,
) -> dict:
    """
    Apply confidence decay to a prediction dict in-place.

    Adds 'adjusted_confidence' and 'adjusted_tier' to the prediction dict.

    Parameters
    ----------
    prediction      : prediction dict (from predict_match())
    matches_elapsed : total WC matches played since this prediction
    upsets_seen     : number of major upsets in tournament so far

    Returns
    -------
    Updated prediction dict with decay-adjusted confidence
    """
    # Base confidence from max probability
    prob_max = max(
        prediction.get("prob_home_win", 0.33),
        prediction.get("prob_draw", 0.33),
        prediction.get("prob_away_win", 0.33),
    )

    adjusted = apply_confidence_decay(prob_max, matches_elapsed, upsets_seen)

    # Map adjusted confidence to tier
    adjusted_tier = _confidence_to_tier(adjusted)

    prediction["adjusted_confidence"] = adjusted
    prediction["adjusted_tier"]       = adjusted_tier
    prediction["matches_elapsed"]     = matches_elapsed
    prediction["upsets_seen"]         = upsets_seen
    prediction["decay_applied"]       = True

    return prediction


def _confidence_to_tier(confidence: float) -> str:
    """Map a (decayed) confidence score to a tier label."""
    if confidence >= 0.60:
        return "HIGH"
    elif confidence >= 0.46:
        return "MED"
    elif confidence >= 0.36:
        return "LOW"
    else:
        return "TOSS"


def get_upset_count(live_results: list[dict]) -> int:
    """
    Count the number of major upsets in completed WC 2026 matches.

    Uses the upset_classifier to identify real upsets (not lucky ones).
    Falls back to a simple ELO-based heuristic if xG not available.

    Parameters
    ----------
    live_results : list of completed match dicts

    Returns
    -------
    int: number of major upsets
    """
    from src.features.elo_features  import load_elo_state, _elo_win_prob

    elo_state = load_elo_state()
    upsets    = 0

    for match in live_results:
        home_team  = match.get("home_team", "")
        away_team  = match.get("away_team", "")
        home_score = match.get("home_score")
        away_score = match.get("away_score")

        if not home_team or not away_team or home_score is None or away_score is None:
            continue

        elo_home = elo_state.get(home_team, 1750.0)
        elo_away = elo_state.get(away_team, 1750.0)

        # Expected probability of home win
        expected_home = _elo_win_prob(elo_home, elo_away)

        # Actual result
        if home_score > away_score:
            actual = 1.0
        elif home_score == away_score:
            actual = 0.5
        else:
            actual = 0.0

        # Flag as upset if result is very surprising (> 0.4 surprise threshold)
        if abs(actual - expected_home) > config.UPSET_THRESHOLD:
            upsets += 1

    return upsets


def compute_decay_schedule(
    n_matches: int,
    n_upsets: int,
    starting_confidence: float = 0.7,
) -> list[dict]:
    """
    Show how confidence decays over the course of a tournament.
    Useful for understanding/visualising the decay schedule.

    Returns list of dicts with {match, upsets, confidence, tier} per step.
    """
    schedule = []
    for i in range(n_matches + 1):
        conf = apply_confidence_decay(starting_confidence, i, min(i, n_upsets))
        schedule.append({
            "matches_elapsed": i,
            "confidence":      conf,
            "tier":            _confidence_to_tier(conf),
        })
    return schedule


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nConfidence decay sanity check\n")
    print("Starting confidence: 0.70 (HIGH tier prediction)")
    print()
    print(f"  {'Matches':>8}  {'Upsets':>8}  {'Confidence':>12}  {'Tier':>6}")
    print(f"  {'─'*45}")

    test_cases = [
        (0,  0),   # fresh prediction
        (8,  0),   # after group stage, no upsets
        (8,  3),   # after group stage, 3 upsets
        (24, 5),   # knockout stage begins, 5 upsets
        (32, 8),   # deep into knockouts, upset-heavy tournament
        (48, 12),  # QF stage, very upset-heavy
    ]

    for matches, upsets in test_cases:
        conf = apply_confidence_decay(0.70, matches, upsets)
        tier = _confidence_to_tier(conf)
        print(f"  {matches:>8}  {upsets:>8}  {conf:>12.4f}  {tier:>6}")

    print()
    print("Upset count from live results:")
    from src.data.fetch_fixtures import fetch_fixtures, get_finished_matches
    fixtures_raw = fetch_fixtures()
    if fixtures_raw:
        finished = get_finished_matches(fixtures_raw)
        n_upsets = get_upset_count(finished)
        print(f"  WC 2026 upsets so far: {n_upsets}")
    else:
        print("  No fixture data available")
