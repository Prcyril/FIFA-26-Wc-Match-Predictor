"""
updater/group_tracker.py
─────────────────────────
Tracks live group standings and infers qualification/must-win flags.

Updated after each match result during the tournament.
Feeds into tournament_features.py for the next round of predictions.

State file: data/processed/group_standings.json
  Structure mirrors football-data.org standings response, extended with
  inferred flags: qualified, eliminated, must_win.

Usage:
    from src.updater.group_tracker import update_group_standings
    update_group_standings(match_results)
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


def load_group_standings() -> dict:
    """Load current group standings from state file."""
    path = Path(config.PROCESSED_DIR) / "group_standings.json"
    if not path.exists() or path.stat().st_size == 0:
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        logger.warning(f"group_standings.json is corrupt — returning empty standings")
        return {}


def save_group_standings(standings: dict) -> None:
    """Save updated group standings to state file."""
    path = Path(config.PROCESSED_DIR) / "group_standings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(standings, indent=2, ensure_ascii=False))


def build_standings_from_results(results: list[dict]) -> dict:
    """
    Build group standings from a list of completed match results.

    Uses only WC 2026 group stage results. Computes points, GD, GF.
    Applies WC tiebreaker rules (head-to-head simplified).

    Parameters
    ----------
    results : list of match dicts with home_team, away_team, home_score,
              away_score, stage, group

    Returns
    -------
    standings dict: group_label → list of team stats dicts, sorted by position
    """
    # Filter to group stage only
    group_matches = [
        r for r in results
        if r.get("stage", "").upper().replace(" ", "_").startswith("GROUP")
        and r.get("home_score") is not None
        and r.get("away_score") is not None
    ]

    # Collect all teams per group
    groups: dict[str, dict[str, dict]] = {}

    for match in group_matches:
        group = match.get("group", "GROUP_A") or "GROUP_A"
        # Normalise group key: "GROUP_A" or "Group A" → "A"
        group_key = group.replace("GROUP_", "").replace("Group ", "").strip()

        home  = match["home_team"]
        away  = match["away_team"]
        hs    = int(match["home_score"])
        as_   = int(match["away_score"])

        if group_key not in groups:
            groups[group_key] = {}

        for team, scored, conceded in [(home, hs, as_), (away, as_, hs)]:
            if team not in groups[group_key]:
                groups[group_key][team] = {
                    "team":       team,
                    "played":     0,
                    "won":        0,
                    "drawn":      0,
                    "lost":       0,
                    "goals_for":  0,
                    "goals_against": 0,
                    "gd":         0,
                    "points":     0,
                }

            row = groups[group_key][team]
            row["played"]        += 1
            row["goals_for"]     += scored
            row["goals_against"] += conceded
            row["gd"]             = row["goals_for"] - row["goals_against"]

            if scored > conceded:
                row["won"]    += 1
                row["points"] += 3
            elif scored == conceded:
                row["drawn"]  += 1
                row["points"] += 1
            else:
                row["lost"]   += 1

    # Sort each group: points → GD → GF (simplified, no full H2H tiebreaker)
    sorted_groups = {}
    for group_key, teams in groups.items():
        sorted_teams = sorted(
            teams.values(),
            key=lambda t: (t["points"], t["gd"], t["goals_for"]),
            reverse=True,
        )
        # Add position and qualification flags
        for pos, team_data in enumerate(sorted_teams, start=1):
            n_played       = team_data["played"]
            max_games      = 3  # group stage has 3 games per team
            remaining      = max_games - n_played
            team_data["position"]  = pos
            team_data["qualified"] = _is_qualified(pos, n_played, sorted_teams)
            team_data["eliminated"] = _is_eliminated(pos, n_played, sorted_teams)
            team_data["must_win"]  = (
                not team_data["qualified"] and
                not team_data["eliminated"] and
                remaining <= 1 and
                pos >= 3
            )

        sorted_groups[group_key] = sorted_teams

    return sorted_groups


def _is_qualified(
    position: int,
    games_played: int,
    group_table: list[dict],
) -> bool:
    """
    Return True if a team has mathematically qualified.

    In a 4-team group, top 2 qualify. Team qualifies if they can't
    be overtaken by the 3rd-place team with remaining games.
    """
    if games_played < 2:
        return False
    if position <= 2 and games_played == 3:
        return True   # All games played — top 2 always qualify

    if position > 2:
        return False   # Can only assess qualification for top 2

    # Check if 3rd-place team can still catch up
    if len(group_table) < 3:
        return False

    third_pts   = group_table[2]["points"]
    third_played = group_table[2]["played"]
    third_remaining = 3 - third_played
    third_max_pts = third_pts + third_remaining * 3

    our_pts = group_table[position - 1]["points"]
    return our_pts > third_max_pts


def _is_eliminated(
    position: int,
    games_played: int,
    group_table: list[dict],
) -> bool:
    """Return True if a team is mathematically eliminated."""
    if games_played == 3:
        return position > 2   # All games played, outside top 2

    if position <= 2:
        return False   # Top 2 can't be eliminated yet

    # Can 3rd/4th-place team still reach 2nd place?
    our_pts     = group_table[position - 1]["points"]
    remaining   = 3 - games_played
    our_max_pts = our_pts + remaining * 3

    if len(group_table) < 2:
        return False

    second_pts = group_table[1]["points"]
    return our_max_pts < second_pts


def update_group_standings(
    match_results: list[dict],
    existing_standings: dict | None = None,
) -> dict:
    """
    Update group standings after a set of match results.

    Parameters
    ----------
    match_results      : new completed matches to incorporate
    existing_standings : current standings (loads from file if None)

    Returns
    -------
    Updated standings dict. Also saved to disk.
    """
    # Load all live results and rebuild standings from scratch
    # (simpler than incremental updates — avoids state corruption)
    live_results_path = Path(config.PROCESSED_DIR) / "wc_2026_results_live.csv"

    all_results = list(match_results)  # start with new results

    if live_results_path.exists() and live_results_path.stat().st_size > 0:
        try:
            existing_df = pd.read_csv(live_results_path)
            existing_list = existing_df.to_dict("records")
            # Add new results that aren't already in the file
            existing_ids = {str(r.get("match_id")) for r in existing_list}
            new_ones = [r for r in match_results if str(r.get("match_id")) not in existing_ids]
            all_results = existing_list + new_ones
        except Exception as e:
            logger.warning(f"Could not load existing results: {e}")

    standings = build_standings_from_results(all_results)
    save_group_standings(standings)

    # Summary log
    qualified_teams = []
    eliminated_teams = []
    for group, teams in standings.items():
        for t in teams:
            if t.get("qualified"):
                qualified_teams.append(t["team"])
            if t.get("eliminated"):
                eliminated_teams.append(t["team"])

    if qualified_teams:
        logger.info(f"Qualified ({len(qualified_teams)}): {', '.join(qualified_teams[:8])}")
    if eliminated_teams:
        logger.info(f"Eliminated ({len(eliminated_teams)}): {', '.join(eliminated_teams[:8])}")

    return standings


def get_team_status(team: str, standings: dict | None = None) -> dict:
    """
    Get current group stage status for a team.

    Returns dict with: position, points, qualified, eliminated, must_win
    """
    if standings is None:
        standings = load_group_standings()

    for group_teams in standings.values():
        for t in group_teams:
            if t.get("team") == team:
                return t

    return {
        "team":       team,
        "position":   99,
        "points":     0,
        "played":     0,
        "qualified":  False,
        "eliminated": False,
        "must_win":   False,
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.fetch_fixtures import fetch_fixtures, parse_fixtures, get_finished_matches

    fixtures_raw = fetch_fixtures()
    if fixtures_raw:
        finished = get_finished_matches(fixtures_raw)
        print(f"\nBuilding standings from {len(finished)} completed WC 2026 matches ...\n")
        standings = update_group_standings(finished)

        for group, teams in sorted(standings.items()):
            print(f"Group {group}:")
            for t in teams:
                flags = []
                if t.get("qualified"):   flags.append("Q")
                if t.get("eliminated"):  flags.append("X")
                if t.get("must_win"):    flags.append("!")
                flag_str = " [" + "/".join(flags) + "]" if flags else ""
                print(
                    f"  {t['position']}. {t['team']:<20} "
                    f"P={t['played']} W={t['won']} D={t['drawn']} L={t['lost']} "
                    f"GD={t['gd']:+d} Pts={t['points']}{flag_str}"
                )
            print()
    else:
        print("No fixture data — run fetch_fixtures first")
