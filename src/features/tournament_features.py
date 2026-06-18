"""
tournament_features.py
──────────────────────
Tournament context features — group stage vs knockout incentives.

Group stage game 3 has complex incentive structures — dead rubbers,
teams managing rotation, or needing a specific result. Knockout games
are pure win-or-go-home. These drive genuinely different model dynamics
and need explicit encoding.

Input:  fixture context dict + optional group standings dict
Output columns:
  stage_group              1 if group stage, 0 otherwise
  stage_knockout           1 if knockout round, 0 otherwise
  stage_r32                1 if Round of 32
  stage_r16                1 if Round of 16
  stage_qf                 1 if Quarter Final
  stage_sf                 1 if Semi Final
  stage_final              1 if Final
  stage_ordinal            numeric stage order (0=group, 1=R32, 2=R16, 3=QF, 4=SF, 5=Final)
  group_game_num           group stage game number (1, 2, or 3); 0 for knockouts
  qualified_a              1 if team_a already qualified before this match
  qualified_b              1 if team_b already qualified
  both_qualified           1 if both teams already qualified (dead rubber risk)
  must_win_a               1 if team_a must win to stay alive
  must_win_b               1 if team_b must win to stay alive
  elimination_pressure_a   0-1 score: how urgently team_a needs a result
  elimination_pressure_b
  pressure_delta           elimination_pressure_a - elimination_pressure_b
  dead_rubber_risk         1 if both teams already qualified in group stage game 3
"""

import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))

logger = logging.getLogger(__name__)

# Football-data.org stage name → standard label mapping
STAGE_MAP = {
    # Group stage
    "GROUP_STAGE":    "group",
    "GROUP":          "group",
    # Knockout rounds
    "ROUND_OF_32":    "r32",
    "LAST_32":        "r32",
    "ROUND_OF_16":    "r16",
    "LAST_16":        "r16",
    "QUARTER_FINAL":  "qf",
    "QUARTER_FINALS": "qf",
    "SEMI_FINAL":     "sf",
    "SEMI_FINALS":    "sf",
    "THIRD_PLACE":    "third",
    "FINAL":          "final",
}

STAGE_ORDINAL = {
    "group": 0,
    "r32":   1,
    "r16":   2,
    "qf":    3,
    "sf":    4,
    "third": 4,
    "final": 5,
}


def normalise_stage(raw_stage: str | None) -> str:
    """Convert raw API stage string to standard label."""
    if not raw_stage:
        return "group"
    return STAGE_MAP.get(raw_stage.upper().replace(" ", "_"), "group")


def get_tournament_features(
    team_a: str,
    team_b: str,
    stage_raw: str,
    group_game_num: int = 0,
    group_standings: dict | None = None,
    qualified_a: bool = False,
    qualified_b: bool = False,
    must_win_a: bool = False,
    must_win_b: bool = False,
) -> dict:
    """
    Compute tournament context features for a match.

    Parameters
    ----------
    team_a, team_b    : canonical team names
    stage_raw         : raw stage string from API (e.g. 'GROUP_STAGE', 'ROUND_OF_16')
    group_game_num    : 1, 2, or 3 for group stage; 0 for knockouts
    group_standings   : dict of group standings (for inferring qualification status)
    qualified_a/b     : whether each team has already qualified (pre-computed or inferred)
    must_win_a/b      : whether each team must win (pre-computed or inferred)

    Returns
    -------
    dict of tournament context features
    """
    stage = normalise_stage(stage_raw)
    ordinal = STAGE_ORDINAL.get(stage, 0)

    is_group    = (stage == "group")
    is_knockout = not is_group

    # Infer from standings if not pre-computed
    if group_standings and is_group:
        qualified_a, qualified_b, must_win_a, must_win_b = _infer_pressure_from_standings(
            team_a, team_b, group_game_num, group_standings,
            qualified_a, qualified_b, must_win_a, must_win_b,
        )

    # Elimination pressure score (0-1)
    # Knockout always = 1.0 (win or go home)
    if is_knockout:
        pressure_a = 1.0
        pressure_b = 1.0
    elif group_game_num == 3:
        # Game 3: pressure depends on current standings
        pressure_a = 0.9 if must_win_a else (0.3 if qualified_a else 0.6)
        pressure_b = 0.9 if must_win_b else (0.3 if qualified_b else 0.6)
    elif group_game_num == 2:
        pressure_a = 0.7 if must_win_a else 0.4
        pressure_b = 0.7 if must_win_b else 0.4
    else:
        # Game 1: lowest pressure
        pressure_a = 0.2
        pressure_b = 0.2

    both_qualified = qualified_a and qualified_b
    dead_rubber = both_qualified and is_group and group_game_num == 3

    return {
        # Stage encoding
        "stage_group":     int(stage == "group"),
        "stage_knockout":  int(is_knockout),
        "stage_r32":       int(stage == "r32"),
        "stage_r16":       int(stage == "r16"),
        "stage_qf":        int(stage == "qf"),
        "stage_sf":        int(stage == "sf"),
        "stage_final":     int(stage == "final"),
        "stage_ordinal":   ordinal,

        # Group stage position
        "group_game_num":  group_game_num if is_group else 0,

        # Qualification / pressure
        "qualified_a":          int(qualified_a),
        "qualified_b":          int(qualified_b),
        "both_qualified":       int(both_qualified),
        "must_win_a":           int(must_win_a),
        "must_win_b":           int(must_win_b),
        "elimination_pressure_a": round(pressure_a, 2),
        "elimination_pressure_b": round(pressure_b, 2),
        "pressure_delta":         round(pressure_a - pressure_b, 2),
        "dead_rubber_risk":       int(dead_rubber),
    }


def _infer_pressure_from_standings(
    team_a: str,
    team_b: str,
    group_game_num: int,
    group_standings: dict,
    qualified_a: bool,
    qualified_b: bool,
    must_win_a: bool,
    must_win_b: bool,
) -> tuple[bool, bool, bool, bool]:
    """
    Infer qualification and must-win status from live group standings.
    Returns (qualified_a, qualified_b, must_win_a, must_win_b).
    """
    if not group_standings:
        return qualified_a, qualified_b, must_win_a, must_win_b

    standings = group_standings.get("standings", [])
    if not standings:
        return qualified_a, qualified_b, must_win_a, must_win_b

    # Flatten all groups into a single lookup
    team_status: dict[str, dict] = {}
    for group in standings:
        for entry in group.get("table", []):
            team_name = entry.get("team", {}).get("name", "")
            if team_name:
                team_status[team_name] = {
                    "position": entry.get("position", 99),
                    "points":   entry.get("points", 0),
                    "won":      entry.get("won", 0),
                    "drawn":    entry.get("draw", 0),
                    "lost":     entry.get("lost", 0),
                    "played":   entry.get("playedGames", 0),
                }

    status_a = team_status.get(team_a, {})
    status_b = team_status.get(team_b, {})

    # Top 2 in each group of 4 qualify automatically in the 48-team format
    if status_a:
        qualified_a = status_a.get("position", 99) <= 2 and status_a.get("played", 0) >= 3
        must_win_a  = (
            status_a.get("position", 99) >= 3 and
            group_game_num >= 2 and
            not qualified_a
        )
    if status_b:
        qualified_b = status_b.get("position", 99) <= 2 and status_b.get("played", 0) >= 3
        must_win_b  = (
            status_b.get("position", 99) >= 3 and
            group_game_num >= 2 and
            not qualified_b
        )

    return qualified_a, qualified_b, must_win_a, must_win_b


def parse_fixture_stage(fixture: dict) -> tuple[str, int]:
    """
    Extract stage and group game number from a fixture dict
    (as returned by fetch_fixtures.parse_fixtures).

    Returns (stage_raw, group_game_num).
    """
    stage_raw     = fixture.get("stage", "GROUP_STAGE")
    matchday      = fixture.get("matchday") or 0
    group_game_num = int(matchday) if stage_raw and "GROUP" in stage_raw.upper() else 0
    return stage_raw, group_game_num


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\nTournament feature sanity check\n")

    test_cases = [
        # (team_a, team_b, stage, game_num, q_a, q_b, mw_a, mw_b, label)
        ("Brazil", "France",    "FINAL",        0, False, False, False, False, "Final"),
        ("England", "Panama",   "GROUP_STAGE",  1, False, False, False, False, "Group game 1"),
        ("Spain",   "Germany",  "GROUP_STAGE",  3, True,  True,  False, False, "Dead rubber"),
        ("Morocco", "Croatia",  "GROUP_STAGE",  3, False, False, True,  True,  "Must-win game"),
        ("France",  "Morocco",  "SEMI_FINAL",   0, False, False, False, False, "Semi-final"),
        ("Brazil",  "Argentina","QUARTER_FINAL",0, False, False, False, False, "QF"),
    ]

    for a, b, stage, gn, qa, qb, mwa, mwb, label in test_cases:
        f = get_tournament_features(a, b, stage, gn, None, qa, qb, mwa, mwb)
        print(
            f"  {label:<20} "
            f"ordinal={f['stage_ordinal']}  "
            f"gn={f['group_game_num']}  "
            f"q_a={f['qualified_a']}  "
            f"q_b={f['qualified_b']}  "
            f"pressure={f['elimination_pressure_a']:.1f}/{f['elimination_pressure_b']:.1f}  "
            f"dead_rubber={f['dead_rubber_risk']}"
        )
