"""
simulation/bracket.py
──────────────────────
WC 2026 bracket logic: group stage → R32 → R16 → QF → SF → Final.

The 2026 World Cup uses a new 48-team format:
  - 12 groups of 4 teams
  - Top 2 from each group (24 teams) + 8 best 3rd-place teams (8 teams) = 32 teams
  - Round of 32 → R16 → QF → SF → 3rd place + Final

This module handles:
  1. Loading group assignments and current standings
  2. Determining next knockout fixtures from group results
  3. Simulating group stage outcomes (for Monte Carlo)
  4. Advancing bracket state match by match

Key design: bracket state is a simple dict — no complex OOP.
Passed between monte_carlo.py simulation runs as immutable snapshots.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

# WC 2026 48-team group structure (placeholder — update with actual draw)
# 12 groups of 4: A through L
WC_2026_GROUPS: dict[str, list[str]] = {
    "A": ["United States", "Panama", "Bolivia", "New Zealand"],
    "B": ["Mexico", "Ecuador", "Uruguay", "Senegal"],
    "C": ["Argentina", "Venezuela", "Australia", "Nigeria"],
    "D": ["France", "Colombia", "Japan", "Morocco"],
    "E": ["Spain", "Brazil", "Belgium", "Serbia"],
    "F": ["Germany", "South Korea", "Iran", "Costa Rica"],
    "G": ["Portugal", "Netherlands", "Algeria", "Croatia"],
    "H": ["England", "Tunisia", "Slovakia", "Honduras"],
    "I": ["Italy", "Saudi Arabia", "Côte d'Ivoire", "Uzbekistan"],
    "J": ["Ukraine", "Denmark", "Ghana", "Fiji"],
    "K": ["Poland", "Egypt", "Kuwait", "South Africa"],
    "L": ["Switzerland", "Cameroon", "Paraguay", "Qatar"],
}

# R32 bracket seeding: which groups feed which R32 slots
# In WC 2026: 1st and 2nd place in each group advance directly
# 8 best 3rd-place teams also advance (by points/GD across all groups)
# This simplified bracket maps group winners to R32 matchups
R32_BRACKET = [
    ("A1", "B2"), ("C1", "D2"), ("E1", "F2"), ("G1", "H2"),
    ("I1", "J2"), ("K1", "L2"), ("A2", "B1"), ("C2", "D1"),
    ("E2", "F1"), ("G2", "H1"), ("I2", "J1"), ("K2", "L1"),
    # 8 best 3rd-place teams fill remaining slots
    ("3rd_1", "3rd_2"), ("3rd_3", "3rd_4"),
    ("3rd_5", "3rd_6"), ("3rd_7", "3rd_8"),
]

STAGE_ORDER = ["group", "r32", "r16", "qf", "sf", "final"]
KNOCKOUT_STAGES = ["r32", "r16", "qf", "sf", "final"]


def load_group_draw() -> dict[str, list[str]]:
    """
    Load group assignments. Uses static WC_2026_GROUPS as default,
    overridden by data/raw/wc_2026_groups.json if available.
    """
    path = Path(config.RAW_DIR) / "wc_2026_groups.json"
    if path.exists():
        try:
            raw = json.loads(path.read_text())
            # football-data.org format: teams list with group field
            teams_list = raw.get("teams", [])
            if teams_list:
                groups: dict[str, list[str]] = {}
                for t in teams_list:
                    group = t.get("group", "")
                    name  = t.get("name", "")
                    if group and name:
                        groups.setdefault(group, []).append(name)
                if groups:
                    return groups
        except Exception as e:
            logger.debug(f"Could not parse wc_2026_groups.json: {e}")
    return WC_2026_GROUPS.copy()


def simulate_group_stage(
    groups: dict[str, list[str]],
    predict_fn,
    rng: np.random.Generator,
    df=None,
    shootouts_df=None,
    elo_state: dict | None = None,
    squad_data: dict | None = None,
    venue_meta: dict | None = None,
    feature_cache: dict | None = None,
) -> dict[str, dict]:
    """
    Simulate the entire group stage.

    For each group, simulates all 6 matches (round-robin of 4 teams),
    records points/GD, and returns the standings per group.

    Parameters
    ----------
    groups      : dict of group_label → [team, team, team, team]
    predict_fn  : callable(team_a, team_b, ...) → (prob_home, prob_draw, prob_away)
    rng         : numpy random generator
    df, shootouts_df, elo_state, squad_data, venue_meta : passed to predict_fn

    Returns
    -------
    dict: group_label → sorted list of {team, points, gd, goals_for, position}
    """
    import pandas as pd
    from src.features.feature_pipeline import build_match_features

    group_results: dict[str, list[dict]] = {}

    for group_label, teams in groups.items():
        # Initialise standings
        standings = {
            t: {"team": t, "points": 0, "gd": 0, "goals_for": 0,
                "won": 0, "drawn": 0, "lost": 0, "played": 0}
            for t in teams
        }

        # Round-robin: all combinations
        for i, team_a in enumerate(teams):
            for team_b in teams[i+1:]:
                try:
                    cache_key = (team_a, team_b, "GROUP_STAGE")
                    if feature_cache is not None and cache_key in feature_cache:
                        features = feature_cache[cache_key]
                    else:
                        features = build_match_features(
                            df=df,
                            shootouts_df=shootouts_df,
                            team_a=team_a,
                            team_b=team_b,
                            match_date=pd.Timestamp("2026-06-15"),
                            stage_raw="GROUP_STAGE",
                            group_game_num=1,
                            elo_state=elo_state,
                            squad_data=squad_data,
                            venue_metadata=venue_meta,
                        )
                        if feature_cache is not None:
                            feature_cache[cache_key] = features
                    ph, pd_, pa = predict_fn(features)
                except Exception:
                    ph, pd_, pa = 0.40, 0.25, 0.35

                # Sample outcome
                outcome = rng.choice(["home", "draw", "away"], p=[ph, pd_, pa])

                # Simulated scoreline (simplified: 1-0, 0-0, 0-1)
                if outcome == "home":
                    gs_a, gs_b = 1, 0
                    standings[team_a]["points"] += 3
                    standings[team_a]["won"] += 1
                    standings[team_b]["lost"] += 1
                elif outcome == "draw":
                    gs_a, gs_b = 0, 0
                    standings[team_a]["points"] += 1
                    standings[team_b]["points"] += 1
                    standings[team_a]["drawn"] += 1
                    standings[team_b]["drawn"] += 1
                else:
                    gs_a, gs_b = 0, 1
                    standings[team_b]["points"] += 3
                    standings[team_b]["won"] += 1
                    standings[team_a]["lost"] += 1

                for team, gs, gc in [(team_a, gs_a, gs_b), (team_b, gs_b, gs_a)]:
                    standings[team]["goals_for"] += gs
                    standings[team]["gd"] += gs - gc
                    standings[team]["played"] += 1

        # Sort: points → GD → GF
        sorted_teams = sorted(
            standings.values(),
            key=lambda t: (t["points"], t["gd"], t["goals_for"]),
            reverse=True,
        )
        for pos, t in enumerate(sorted_teams, 1):
            t["position"] = pos

        group_results[group_label] = sorted_teams

    return group_results


def get_qualifiers_from_groups(
    group_results: dict[str, list[dict]],
) -> tuple[dict[str, str], list[dict]]:
    """
    Extract qualifiers from group stage results.

    Returns
    -------
    qualified : dict of slot_id → team_name (e.g. "A1" → "United States")
    third_place : sorted list of all 3rd-place teams (for best-3rd selection)
    """
    qualified: dict[str, str] = {}
    third_place: list[dict] = []

    for group_label, teams in group_results.items():
        if len(teams) >= 1:
            qualified[f"{group_label}1"] = teams[0]["team"]
        if len(teams) >= 2:
            qualified[f"{group_label}2"] = teams[1]["team"]
        if len(teams) >= 3:
            third = teams[2].copy()
            third["group"] = group_label
            third_place.append(third)

    # Best 8 third-place teams also qualify (by points, GD, GF)
    best_thirds = sorted(
        third_place,
        key=lambda t: (t["points"], t["gd"], t["goals_for"]),
        reverse=True,
    )[:8]
    for i, t in enumerate(best_thirds, 1):
        qualified[f"3rd_{i}"] = t["team"]

    return qualified, third_place


def build_r32_fixtures(qualified: dict[str, str]) -> list[tuple[str, str]]:
    """
    Build Round of 32 fixtures from qualified teams.

    Returns list of (team_a, team_b) tuples.
    """
    fixtures = []
    for slot_a, slot_b in R32_BRACKET:
        team_a = qualified.get(slot_a)
        team_b = qualified.get(slot_b)
        if team_a and team_b:
            fixtures.append((team_a, team_b))
        elif team_a:
            fixtures.append((team_a, "TBD"))
        elif team_b:
            fixtures.append(("TBD", team_b))
    return fixtures


def simulate_knockout_round(
    fixtures: list[tuple[str, str]],
    predict_fn,
    shootout_fn,
    rng: np.random.Generator,
    stage: str,
    df=None,
    shootouts_df=None,
    elo_state: dict | None = None,
    squad_data: dict | None = None,
    venue_meta: dict | None = None,
    feature_cache: dict | None = None,
) -> list[str]:
    """
    Simulate a single knockout round.

    For each fixture:
      - Get win probabilities from predict_fn
      - Sample outcome
      - If draw: invoke shootout_fn to determine winner
      - Advance winner to next round

    Returns list of winners (one per fixture).
    """
    import pandas as pd
    from src.features.feature_pipeline import build_match_features

    is_penalty_round = stage in ("qf", "sf", "final")
    winners = []

    for team_a, team_b in fixtures:
        if team_a == "TBD" or team_b == "TBD":
            winners.append(team_a if team_b == "TBD" else team_b)
            continue

        try:
            cache_key = (team_a, team_b, stage.upper())
            if feature_cache is not None and cache_key in feature_cache:
                features = feature_cache[cache_key]
            else:
                features = build_match_features(
                    df=df,
                    shootouts_df=shootouts_df,
                    team_a=team_a,
                    team_b=team_b,
                    match_date=pd.Timestamp("2026-07-01"),
                    stage_raw=stage.upper(),
                    group_game_num=0,
                    elo_state=elo_state,
                    squad_data=squad_data,
                    venue_metadata=venue_meta,
                )
                if feature_cache is not None:
                    feature_cache[cache_key] = features
            ph, pd_, pa = predict_fn(features)
        except Exception:
            features = {}
            ph, pd_, pa = 0.40, 0.20, 0.40

        # In knockout: no draws allowed — if draw sampled, go to penalties
        # Adjust: remove draw probability and redistribute to home/away
        if is_penalty_round and pd_ > 0:
            # Draw → penalty shootout
            # Probability of reaching penalties = pd_
            # Probability of winning from penalty = shootout prob
            shootout_prob_a = shootout_fn(team_a, team_b, features)
            ph_total = ph + pd_ * shootout_prob_a
            pa_total = pa + pd_ * (1 - shootout_prob_a)
            outcome = rng.choice(["home", "away"], p=[ph_total, pa_total])
        else:
            # Earlier knockout rounds: redistribute draw to H/A 50/50
            ph_adj = ph + pd_ * 0.5
            pa_adj = pa + pd_ * 0.5
            outcome = rng.choice(["home", "away"], p=[ph_adj, pa_adj])

        winners.append(team_a if outcome == "home" else team_b)

    return winners


def pair_for_next_round(winners: list[str]) -> list[tuple[str, str]]:
    """Pair winners into next-round fixtures (sequential pairing)."""
    fixtures = []
    for i in range(0, len(winners) - 1, 2):
        fixtures.append((winners[i], winners[i + 1]))
    return fixtures


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    groups = load_group_draw()
    print(f"\nWC 2026 group draw loaded: {len(groups)} groups\n")
    for label, teams in sorted(groups.items()):
        print(f"  Group {label}: {', '.join(teams)}")
    print()

    # Show R32 bracket structure
    print("Round of 32 bracket slots:")
    for i, (a, b) in enumerate(R32_BRACKET, 1):
        print(f"  Match {i:2d}: {a} vs {b}")
