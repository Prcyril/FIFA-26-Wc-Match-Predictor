"""
updater/elo.py
──────────────
ELO rating updater — runs after every match result.

Key design: higher K-factor for upsets (Morocco beats Spain → update hard).
This implements the core feedback loop from PLAN.md §5.1.

State file: data/processed/elo_state.json
  Updated in-place after each match. JSON = human-readable for debugging.

Usage:
    from src.updater.elo import update_elo_after_match, update_elo_state_file
    update_elo_state_file(results_list)  # pass list of {home_team, away_team, ...}
"""

import json
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.features.elo_features import load_elo_state, get_elo, _elo_win_prob

logger = logging.getLogger(__name__)


def update_elo_after_match(
    elo_a: float,
    elo_b: float,
    result: float,
    tournament: str = "FIFA World Cup",
    k_base: float | None = None,
    upset_k_multiplier: float | None = None,
    upset_threshold: float | None = None,
) -> tuple[float, float]:
    """
    Update ELO ratings after a single match.

    The key insight: when the result is surprising (upset), the K-factor
    is multiplied by upset_k_multiplier so the model learns faster.

    Parameters
    ----------
    elo_a              : current ELO of team_a (home/first team)
    elo_b              : current ELO of team_b
    result             : actual result from team_a's perspective
                         1.0 = team_a win, 0.5 = draw, 0.0 = team_b win
    tournament         : used to weight K-factor by match importance
    k_base             : base K-factor (from config if None)
    upset_k_multiplier : K multiplier for upsets (from config if None)
    upset_threshold    : |result - expected| threshold to flag as upset

    Returns
    -------
    (new_elo_a, new_elo_b)
    """
    k_base             = k_base or config.ELO_K_BASE
    upset_k_multiplier = upset_k_multiplier or config.UPSET_K_MULTIPLIER
    upset_threshold    = upset_threshold or config.UPSET_THRESHOLD

    # Tournament importance multiplier
    t_weight = config.TOURNAMENT_WEIGHTS.get(tournament, 0.9)

    expected_a  = _elo_win_prob(elo_a, elo_b)
    surprise    = abs(result - expected_a)
    is_upset    = surprise > upset_threshold

    k_factor    = k_base * t_weight
    if is_upset:
        k_factor *= upset_k_multiplier

    delta_a  = k_factor * (result - expected_a)
    new_a    = elo_a + delta_a
    new_b    = elo_b - delta_a   # zero-sum ELO

    return round(new_a, 1), round(new_b, 1)


def classify_elo_update(
    elo_a: float,
    elo_b: float,
    result: float,
    team_a: str,
    team_b: str,
) -> str:
    """
    Classify the match result for logging and calibration purposes.

    Returns one of: 'expected_result', 'mild_upset', 'major_upset'
    """
    expected_a = _elo_win_prob(elo_a, elo_b)
    surprise   = abs(result - expected_a)

    if surprise <= 0.2:
        return "expected_result"
    elif surprise <= config.UPSET_THRESHOLD:
        return "mild_upset"
    else:
        winner = team_a if result == 1.0 else (team_b if result == 0.0 else "draw")
        logger.info(f"Major upset detected: {winner} in {team_a} vs {team_b} (surprise={surprise:.2f})")
        return "major_upset"


def update_elo_state_file(
    match_results: list[dict],
    elo_state: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Update ELO state for a list of completed match results.

    Each result dict must contain:
      home_team, away_team, home_score, away_score, tournament (optional)

    Parameters
    ----------
    match_results : list of match result dicts
    elo_state     : current ELO state (loads from file if None)

    Returns
    -------
    Updated ELO state dict. Also writes to data/processed/elo_state.json.
    """
    if elo_state is None:
        elo_state = load_elo_state()

    updates = []

    for match in match_results:
        team_a     = match.get("home_team", "")
        team_b     = match.get("away_team", "")
        home_score = match.get("home_score")
        away_score = match.get("away_score")
        tournament = match.get("tournament", "FIFA World Cup")

        if not team_a or not team_b:
            continue
        if home_score is None or away_score is None:
            continue

        elo_a = elo_state.get(team_a, 1750.0)
        elo_b = elo_state.get(team_b, 1750.0)

        # Encode result
        if home_score > away_score:
            result = 1.0
        elif home_score == away_score:
            result = 0.5
        else:
            result = 0.0

        classification = classify_elo_update(elo_a, elo_b, result, team_a, team_b)

        new_a, new_b = update_elo_after_match(
            elo_a, elo_b, result, tournament
        )

        updates.append({
            "team_a": team_a, "team_b": team_b,
            "old_elo_a": elo_a, "old_elo_b": elo_b,
            "new_elo_a": new_a, "new_elo_b": new_b,
            "delta_a": round(new_a - elo_a, 1),
            "result": result, "classification": classification,
        })

        elo_state[team_a] = new_a
        elo_state[team_b] = new_b

        logger.info(
            f"ELO update: {team_a} {elo_a:.0f}→{new_a:.0f} ({new_a-elo_a:+.1f})  |  "
            f"{team_b} {elo_b:.0f}→{new_b:.0f} ({new_b-elo_b:+.1f})  "
            f"[{classification}]"
        )

    # Persist updated state
    state_path = Path(config.PROCESSED_DIR) / "elo_state.json"
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(elo_state, indent=2, ensure_ascii=False))

    if updates:
        logger.info(f"ELO state updated for {len(updates)} matches → {state_path}")

    return elo_state


def get_elo_update_log(match_results: list[dict]) -> list[dict]:
    """
    Compute what ELO updates WOULD be without writing to disk.
    Useful for previewing or testing.
    """
    elo_state = load_elo_state()
    log = []

    for match in match_results:
        team_a = match.get("home_team", "")
        team_b = match.get("away_team", "")
        hs     = match.get("home_score")
        as_    = match.get("away_score")
        if not team_a or not team_b or hs is None or as_ is None:
            continue

        elo_a  = elo_state.get(team_a, 1750.0)
        elo_b  = elo_state.get(team_b, 1750.0)
        result = 1.0 if hs > as_ else 0.5 if hs == as_ else 0.0
        tournament = match.get("tournament", "FIFA World Cup")

        new_a, new_b = update_elo_after_match(elo_a, elo_b, result, tournament)
        log.append({
            "team_a": team_a, "team_b": team_b,
            "delta_a": round(new_a - elo_a, 1),
            "delta_b": round(new_b - elo_b, 1),
            "result": result,
        })

    return log


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nELO updater sanity check\n")

    # Test: Morocco beats Spain (WC 2022 — major upset)
    elo_spain   = 2050.0
    elo_morocco = 1850.0

    expected_spain = _elo_win_prob(elo_spain, elo_morocco)
    print(f"Spain ({elo_spain:.0f}) vs Morocco ({elo_morocco:.0f})")
    print(f"  Expected Spain win prob: {expected_spain:.0%}")

    # Morocco wins (result from Spain's perspective = 0.0)
    new_spain, new_morocco = update_elo_after_match(elo_spain, elo_morocco, 0.0, "FIFA World Cup")
    print(f"  Morocco wins: Spain {elo_spain:.0f}→{new_spain:.0f} ({new_spain-elo_spain:+.1f})")
    print(f"                Morocco {elo_morocco:.0f}→{new_morocco:.0f} ({new_morocco-elo_morocco:+.1f})")

    # Compare to expected result (Spain wins)
    new_spain2, new_morocco2 = update_elo_after_match(elo_spain, elo_morocco, 1.0, "FIFA World Cup")
    print(f"\n  For comparison — if Spain had won:")
    print(f"  Spain {elo_spain:.0f}→{new_spain2:.0f} ({new_spain2-elo_spain:+.1f})")
    print()
    print(f"  Upset K-multiplier amplification: {abs(new_spain-elo_spain):.1f} vs {abs(new_spain2-elo_spain):.1f} ELO points moved")
