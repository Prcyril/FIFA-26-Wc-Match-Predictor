"""
fetch_fixtures.py
─────────────────
Pulls WC 2026 fixture schedule, live results, and group standings
from football-data.org (free tier, registered key).

Endpoints used:
  GET /competitions/WC/matches?season=2026     → all 104 fixtures
  GET /competitions/WC/standings?season=2026   → group standings
  GET /competitions/WC/teams?season=2026       → teams + group assignments

Rate limit: 10 req/min on free tier.
Strategy:   Cache all responses. Poll once per day. Never poll live.

Usage:
    python -m src.data.fetch_fixtures            # fetch and cache all
    python -m src.data.fetch_fixtures --results  # only fetch today's results
"""

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timezone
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

BASE_URL = "https://api.football-data.org/v4"

# ── Status mappings ───────────────────────────────────────────────────────────
# football-data.org status values
STATUS_FINISHED   = "FINISHED"
STATUS_SCHEDULED  = "TIMED"
STATUS_LIVE       = "IN_PLAY"
STATUS_POSTPONED  = "POSTPONED"


def _headers() -> dict:
    key = config.FOOTBALL_DATA_ORG_KEY
    if not key:
        logger.warning("FOOTBALL_DATA_ORG_KEY not set — requests may be rate-limited")
    return {"X-Auth-Token": key} if key else {}


def _get(endpoint: str, params: dict | None = None) -> dict | None:
    """Make a GET request with rate-limit awareness. Returns None on failure."""
    url = f"{BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, headers=_headers(), params=params, timeout=15)
        if resp.status_code == 429:
            logger.warning("Rate limited by football-data.org — sleeping 60s")
            time.sleep(60)
            resp = requests.get(url, headers=_headers(), params=params, timeout=15)
        resp.raise_for_status()
        time.sleep(1 / config.FOOTBALL_DATA_ORG_RPS)  # honour rate limit
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"football-data.org request failed [{endpoint}]: {e}")
        return None


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["_fetched_at"] = datetime.now(timezone.utc).isoformat()
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    logger.info(f"Saved → {path}")


def _load_json(path: Path) -> dict | None:
    if path.exists() and path.stat().st_size > 0:
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            logger.warning(f"Corrupt/empty cache file: {path} — treating as missing")
    return None


# ── Public functions ──────────────────────────────────────────────────────────

def fetch_fixtures(force: bool = False) -> dict | None:
    """
    Pull all 104 WC 2026 fixtures from football-data.org.

    Returns raw API response dict, also cached to data/raw/wc_2026_fixtures.json.
    Skips API call if cache exists and not forced.
    """
    dest = Path(config.RAW_DIR) / "wc_2026_fixtures.json"

    if dest.exists() and not force:
        logger.info(f"Using cached fixtures: {dest}")
        return _load_json(dest)

    if not config.FOOTBALL_DATA_ORG_KEY:
        logger.error("Cannot fetch fixtures: FOOTBALL_DATA_ORG_KEY not set")
        return _load_json(dest)  # return cache if available, else None

    logger.info("Fetching WC 2026 fixtures from football-data.org ...")
    data = _get(
        f"/competitions/{config.FOOTBALL_DATA_WC_CODE}/matches",
        params={"season": config.API_FOOTBALL_WC_SEASON}
    )
    if data:
        _save_json(data, dest)
    return data


def fetch_standings(force: bool = False) -> dict | None:
    """
    Pull live group standings from football-data.org.
    Used to update qualification flags during the tournament.

    Returns raw API response dict, cached to data/processed/group_standings.json.
    """
    dest = Path(config.PROCESSED_DIR) / "group_standings.json"

    if dest.exists() and not force:
        logger.info(f"Using cached standings: {dest}")
        return _load_json(dest)

    if not config.FOOTBALL_DATA_ORG_KEY:
        logger.warning("Cannot fetch standings: FOOTBALL_DATA_ORG_KEY not set")
        return _load_json(dest)

    logger.info("Fetching WC 2026 group standings ...")
    data = _get(
        f"/competitions/{config.FOOTBALL_DATA_WC_CODE}/standings",
        params={"season": config.API_FOOTBALL_WC_SEASON}
    )
    if data:
        _save_json(data, dest)
    return data


def fetch_groups(force: bool = False) -> dict | None:
    """
    Pull team list with group assignments from football-data.org.
    Cached to data/raw/wc_2026_groups.json.
    """
    dest = Path(config.RAW_DIR) / "wc_2026_groups.json"

    if dest.exists() and not force:
        logger.info(f"Using cached groups: {dest}")
        return _load_json(dest)

    if not config.FOOTBALL_DATA_ORG_KEY:
        logger.warning("Cannot fetch groups: FOOTBALL_DATA_ORG_KEY not set")
        return _load_json(dest)

    logger.info("Fetching WC 2026 group assignments ...")
    data = _get(
        f"/competitions/{config.FOOTBALL_DATA_WC_CODE}/teams",
        params={"season": config.API_FOOTBALL_WC_SEASON}
    )
    if data:
        _save_json(data, dest)
    return data


def parse_fixtures(raw: dict) -> list[dict]:
    """
    Parse football-data.org fixtures response into a clean list of match dicts.

    Returns list of dicts with keys:
        match_id, date, status, stage, group,
        home_team, away_team, home_score, away_score,
        venue_city, matchday
    """
    from src.data.team_names import normalise

    matches = []
    for m in raw.get("matches", []):
        home_score = None
        away_score = None
        if m.get("score", {}).get("fullTime"):
            ft = m["score"]["fullTime"]
            home_score = ft.get("home")
            away_score = ft.get("away")

        matches.append({
            "match_id":   m.get("id"),
            "date":       m.get("utcDate", "")[:10],    # YYYY-MM-DD
            "status":     m.get("status"),
            "stage":      m.get("stage"),               # GROUP_STAGE / ROUND_OF_32 etc
            "group":      m.get("group"),                # GROUP_A, GROUP_B, ...
            "matchday":   m.get("matchday"),
            "home_team":  normalise(m.get("homeTeam", {}).get("name", "")),
            "away_team":  normalise(m.get("awayTeam", {}).get("name", "")),
            "home_score": home_score,
            "away_score": away_score,
            "venue_city": m.get("venue"),
        })
    return matches


def get_finished_matches(raw: dict) -> list[dict]:
    """Return only completed matches from parsed fixture list."""
    return [m for m in parse_fixtures(raw) if m["status"] == STATUS_FINISHED]


def get_todays_fixtures(raw: dict) -> list[dict]:
    """Return today's scheduled matches."""
    today = date.today().isoformat()
    return [
        m for m in parse_fixtures(raw)
        if m["date"] == today and m["status"] in (STATUS_SCHEDULED, STATUS_LIVE)
    ]


def update_live_results(raw: dict) -> None:
    """
    Append newly finished matches to the live results CSV.
    Skips matches already recorded (idempotent).
    """
    import pandas as pd

    dest = Path(config.PROCESSED_DIR) / "wc_2026_results_live.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)

    finished = get_finished_matches(raw)
    if not finished:
        logger.info("No finished matches to record")
        return

    new_df = pd.DataFrame(finished)

    if dest.exists():
        existing = pd.DataFrame() if dest.stat().st_size == 0 else pd.read_csv(dest)
        existing_ids = set(existing["match_id"].astype(str)) if not existing.empty else set()
        new_df = new_df[~new_df["match_id"].astype(str).isin(existing_ids)]
        if new_df.empty:
            logger.info("Live results already up to date")
            return
        combined = pd.concat([existing, new_df], ignore_index=True)
    else:
        combined = new_df

    combined = combined.sort_values("date").reset_index(drop=True)
    combined.to_csv(dest, index=False)
    logger.info(f"Added {len(new_df)} new results → {dest} (total: {len(combined)})")


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch WC 2026 fixtures from football-data.org")
    parser.add_argument("--force",   action="store_true", help="Force re-fetch even if cached")
    parser.add_argument("--results", action="store_true", help="Only update live results CSV")
    args = parser.parse_args()

    fixtures_raw = fetch_fixtures(force=args.force)

    if fixtures_raw:
        all_matches = parse_fixtures(fixtures_raw)
        finished    = get_finished_matches(fixtures_raw)
        today       = get_todays_fixtures(fixtures_raw)

        if args.results or True:   # always update results
            update_live_results(fixtures_raw)

        fetch_standings(force=args.force)
        fetch_groups(force=args.force)

        print(f"\n{'─'*50}")
        print(f"Total fixtures   : {len(all_matches)}")
        print(f"Completed        : {len(finished)}")
        print(f"Today's matches  : {len(today)}")
        print(f"{'─'*50}\n")
        for m in today:
            print(f"  {m['home_team']} vs {m['away_team']}  [{m['stage']}]")
    else:
        print("No fixture data available. Check API key or cache.")
