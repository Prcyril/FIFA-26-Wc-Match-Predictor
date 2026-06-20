"""
fetch_squads.py
───────────────
Downloads squad lists for all 48 WC 2026 teams from API-Football.

Endpoint:
  GET /players?league=1&season=2026&page={n}   (paginated)

Rate limit: 100 req/day free tier.
Strategy:   Pull once pre-tournament, cache to data/raw/wc_2026_squads.json.
            Only re-pull if --force flag or a major injury event triggers it.

Squad data drives:
  - squad_features.py  (top-5 league %, squad depth, avg club tier)
  - live_overrides     (star player absent flag)

Usage:
    python -m src.data.fetch_squads          # pull and cache
    python -m src.data.fetch_squads --force  # force refresh
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

BASE_URL = "https://v3.football.api-sports.io"

# ── Top-5 league identifiers (API-Football league IDs) ────────────────────────
TOP5_LEAGUE_IDS = {
    39:  "Premier League",
    140: "La Liga",
    78:  "Bundesliga",
    135: "Serie A",
    61:  "Ligue 1",
}

# Club tier map: API-Football league_id → tier (1=top, 2=second, 3=lower)
LEAGUE_TIER = {
    39: 1, 140: 1, 78: 1, 135: 1, 61: 1,       # Top 5
    2: 1,                                         # Champions League (club tier 1)
    3: 1,                                         # UEFA Europa League
    88: 2, 94: 2, 71: 2, 203: 2, 253: 2,        # Eredivisie, Liga Portugal, Brazil, etc
}


def _headers() -> dict:
    key = config.API_FOOTBALL_KEY
    if not key:
        raise ValueError("API_FOOTBALL_KEY not set in config")
    return {
        "x-rapidapi-key":  key,
        "x-rapidapi-host": "v3.football.api-sports.io",
    }


def _get(endpoint: str, params: dict | None = None) -> dict | None:
    """Single GET with rate-limit sleep. Returns None on failure."""
    url = f"{BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, headers=_headers(), params=params, timeout=15)
        resp.raise_for_status()
        time.sleep(1 / config.API_FOOTBALL_RPS)
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"API-Football request failed [{endpoint}]: {e}")
        return None


def fetch_squads(force: bool = False) -> dict:
    """
    Download all WC 2026 player/squad data from API-Football.

    Paginates through /players?league=1&season=2026 until all pages exhausted.
    Saves to data/raw/wc_2026_squads.json.

    Returns
    -------
    dict keyed by canonical team name → list of player dicts
    """
    dest = Path(config.RAW_DIR) / "wc_2026_squads.json"

    if dest.exists() and not force:
        content = dest.read_text().strip()
        if content:
            logger.info(f"Using cached squads: {dest}")
            return json.loads(content)
        else:
            logger.warning("Squad cache file is empty — re-fetching")

    if not config.API_FOOTBALL_KEY:
        logger.warning("API_FOOTBALL_KEY not set — cannot fetch squads")
        if dest.exists() and dest.stat().st_size > 0:
            return json.loads(dest.read_text())
        return {}

    logger.info("Fetching WC 2026 squads from API-Football (paginated) ...")
    from src.data.team_names import normalise

    all_players: list[dict] = []
    page = 1

    while True:
        logger.info(f"  Page {page} ...")
        data = _get(
            "/players",
            params={
                "league":  config.API_FOOTBALL_WC_LEAGUE,
                "season":  config.API_FOOTBALL_SQUAD_SEASON,
                "page":    page,
            }
        )
        if not data:
            break

        players = data.get("response", [])
        if not players:
            break

        all_players.extend(players)

        # Check pagination
        paging = data.get("paging", {})
        current = paging.get("current", page)
        total   = paging.get("total", 1)
        logger.info(f"  Fetched page {current}/{total} — {len(players)} players")

        if current >= total:
            break
        page += 1

    logger.info(f"Total players fetched: {len(all_players)}")

    # Organise by team
    squads: dict[str, list[dict]] = {}
    for entry in all_players:
        player_info = entry.get("player", {})
        stats_list  = entry.get("statistics", [])

        # Team is in statistics[0].team
        if not stats_list:
            continue
        raw_team = stats_list[0].get("team", {}).get("name", "")
        team = normalise(raw_team)

        # Club is most recent club from statistics
        club_stat  = stats_list[0] if stats_list else {}
        club_name  = club_stat.get("team", {}).get("name", "")
        league_id  = club_stat.get("league", {}).get("id")

        player = {
            "id":           player_info.get("id"),
            "name":         player_info.get("name"),
            "age":          player_info.get("age"),
            "nationality":  player_info.get("nationality"),
            "position":     player_info.get("position"),
            "club":         club_name,
            "club_league_id":   league_id,
            "club_league_name": club_stat.get("league", {}).get("name", ""),
            "in_top5_league":   league_id in TOP5_LEAGUE_IDS,
            "club_tier":        LEAGUE_TIER.get(league_id, 3),
            "appearances":      club_stat.get("games", {}).get("appearences", 0),
            "goals":            club_stat.get("goals", {}).get("total", 0),
            "assists":          club_stat.get("goals", {}).get("assists", 0),
        }

        squads.setdefault(team, []).append(player)

    # Save
    output = {
        "_fetched_at": datetime.now(timezone.utc).isoformat(),
        "_total_players": len(all_players),
        "squads": squads,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    logger.info(f"Saved → {dest}  ({len(squads)} teams)")

    return output


def get_squad(team: str, squads_data: dict | None = None) -> list[dict]:
    """
    Return the squad list for a given canonical team name.
    Loads from cache if squads_data not provided.
    """
    if squads_data is None:
        dest = Path(config.RAW_DIR) / "wc_2026_squads.json"
        if not dest.exists() or dest.stat().st_size == 0:
            logger.warning(f"Squad cache not found or empty at {dest}")
            return []
        squads_data = json.loads(dest.read_text())

    return squads_data.get("squads", {}).get(team, [])


def squad_strength_summary(team: str, squads_data: dict | None = None) -> dict:
    """
    Compute squad strength metrics for a team.

    Returns
    -------
    dict with keys:
        top5_league_pct     : fraction of squad playing in top 5 leagues
        avg_club_tier       : average club tier (1=elite, 3=lower)
        squad_size          : total players in squad
        total_appearances   : aggregate appearances at club level
    """
    players = get_squad(team, squads_data)
    if not players:
        return {
            "top5_league_pct":   0.5,   # neutral prior
            "avg_club_tier":     2.0,
            "squad_size":        23,
            "total_appearances": 0,
        }

    top5 = sum(1 for p in players if p.get("in_top5_league", False))
    tiers = [p.get("club_tier", 2) for p in players]
    apps  = [p.get("appearances", 0) or 0 for p in players]

    return {
        "top5_league_pct":   top5 / len(players) if players else 0.5,
        "avg_club_tier":     sum(tiers) / len(tiers) if tiers else 2.0,
        "squad_size":        len(players),
        "total_appearances": sum(apps),
    }


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch WC 2026 squad lists from API-Football")
    parser.add_argument("--force", action="store_true", help="Force refresh even if cached")
    args = parser.parse_args()

    data = fetch_squads(force=args.force)
    squads = data.get("squads", {})

    print(f"\n{'─'*50}")
    print(f"Teams with squad data: {len(squads)}")
    print(f"Total players:         {data.get('_total_players', 0)}")
    print(f"{'─'*50}")

    # Sample output for first few teams
    for team, players in list(squads.items())[:3]:
        summary = squad_strength_summary(team, data)
        print(f"\n{team} ({len(players)} players)")
        print(f"  Top-5 league: {summary['top5_league_pct']:.0%}")
        print(f"  Avg club tier: {summary['avg_club_tier']:.1f}")
