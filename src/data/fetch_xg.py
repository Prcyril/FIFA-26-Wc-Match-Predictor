"""
fetch_xg.py
───────────
Two-source xG pipeline:

  1. StatsBomb Open Data (historical — WC 2018, WC 2022)
     Free GitHub JSON, via statsbombpy package.
     Used for: upset classifier training, xG feature validation.

  2. API-Football (live — WC 2026)
     Free tier 100 req/day.
     Used for: daily upset classification during the tournament.

Important: StatsBomb and API-Football use different xG models.
           Do NOT mix raw xG values across sources without normalisation.
           We track source provenance on every xG record.

Usage:
    python -m src.data.fetch_xg --historical   # pull StatsBomb WC 2018+2022
    python -m src.data.fetch_xg --live         # pull yesterday's API-Football xG
    python -m src.data.fetch_xg                # pull both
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

# ── StatsBomb competition IDs ─────────────────────────────────────────────────
# competition_id=43 = FIFA World Cup
STATSBOMB_WC_SEASONS = {
    2018: {"competition_id": 43, "season_id": 3},
    2022: {"competition_id": 43, "season_id": 106},
}


# ── 1. StatsBomb historical xG ────────────────────────────────────────────────

def fetch_statsbomb_xg(force: bool = False) -> list[dict]:
    """
    Download xG data for WC 2018 and WC 2022 from StatsBomb Open Data.

    Returns list of per-match xG summaries:
        {match_id, date, home_team, away_team, home_xg, away_xg,
         home_score, away_score, tournament, source}

    Saved to data/cache/statsbomb_wc_xg.parquet
    """
    import pandas as pd

    dest = Path(config.CACHE_DIR) / "statsbomb_wc_xg.parquet"

    if dest.exists() and dest.stat().st_size > 0 and not force:
        logger.info(f"Using cached StatsBomb xG: {dest}")
        return pd.read_parquet(dest).to_dict("records")

    try:
        from statsbombpy import sb
    except ImportError:
        logger.error("statsbombpy not installed. Run: pip install statsbombpy")
        return []

    from src.data.team_names import normalise

    all_records = []

    for year, ids in STATSBOMB_WC_SEASONS.items():
        cid = ids["competition_id"]
        sid = ids["season_id"]
        logger.info(f"Fetching StatsBomb WC {year} (competition={cid}, season={sid}) ...")

        try:
            matches = sb.matches(competition_id=cid, season_id=sid)
        except Exception as e:
            logger.error(f"Failed to fetch StatsBomb WC {year} matches: {e}")
            continue

        logger.info(f"  {len(matches)} matches found")

        for _, match_row in matches.iterrows():
            match_id     = match_row.get("match_id")
            match_date   = str(match_row.get("match_date", ""))[:10]
            home_team    = normalise(str(match_row.get("home_team", {}).get("home_team_name", "") if isinstance(match_row.get("home_team"), dict) else match_row.get("home_team", "")))
            away_team    = normalise(str(match_row.get("away_team", {}).get("away_team_name", "") if isinstance(match_row.get("away_team"), dict) else match_row.get("away_team", "")))
            home_score   = match_row.get("home_score", 0)
            away_score   = match_row.get("away_score", 0)

            try:
                events = sb.events(match_id=match_id)
                shots = events[events["type"] == "Shot"].copy()

                # xG is in 'shot' nested dict in newer statsbombpy versions
                if "shot" in shots.columns:
                    shots["xg"] = shots["shot"].apply(
                        lambda s: s.get("statsbomb_xg", 0) if isinstance(s, dict) else 0
                    )
                elif "statsbomb_xg" in shots.columns:
                    shots["xg"] = shots["statsbomb_xg"]
                else:
                    shots["xg"] = 0

                home_xg = shots[shots["team"] == home_team]["xg"].sum()
                away_xg = shots[shots["team"] == away_team]["xg"].sum()

            except Exception as e:
                logger.warning(f"  xG fetch failed for match {match_id}: {e}")
                home_xg = None
                away_xg = None

            all_records.append({
                "match_id":   match_id,
                "date":       match_date,
                "home_team":  home_team,
                "away_team":  away_team,
                "home_xg":    round(float(home_xg), 3) if home_xg is not None else None,
                "away_xg":    round(float(away_xg), 3) if away_xg is not None else None,
                "home_score": home_score,
                "away_score": away_score,
                "tournament": f"FIFA World Cup {year}",
                "source":     "statsbomb",
                "wc_year":    year,
            })

        logger.info(f"  Processed {len([r for r in all_records if r['wc_year'] == year])} WC {year} matches")

    if all_records:
        df = pd.DataFrame(all_records)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(dest, index=False)
        logger.info(f"Saved StatsBomb xG → {dest}  ({len(df)} matches)")

    return all_records


# ── 2. API-Football live xG ───────────────────────────────────────────────────

def _api_football_get(endpoint: str, params: dict | None = None) -> dict | None:
    """GET from API-Football with rate limit. Returns None on failure."""
    if not config.API_FOOTBALL_KEY:
        logger.warning("API_FOOTBALL_KEY not set — cannot fetch live xG")
        return None

    url = f"https://v3.football.api-sports.io{endpoint}"
    headers = {
        "x-rapidapi-key":  config.API_FOOTBALL_KEY,
        "x-rapidapi-host": "v3.football.api-sports.io",
    }
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        time.sleep(1 / config.API_FOOTBALL_RPS)
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"API-Football request failed [{endpoint}]: {e}")
        return None


def fetch_live_xg(fixture_id: int) -> dict | None:
    """
    Fetch xG statistics for a specific completed fixture from API-Football.

    Returns dict with keys: fixture_id, home_xg, away_xg, source
    Returns None if not available (API key missing, fixture incomplete, etc.)
    """
    if not config.USE_XG_FEATURES:
        return None

    cache_path = Path(config.CACHE_DIR) / "xg_cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() and cache_path.stat().st_size > 0 else {}

    key = str(fixture_id)
    if key in cache:
        return cache[key]

    logger.info(f"Fetching live xG for fixture {fixture_id} ...")
    data = _api_football_get("/fixtures/statistics", params={"fixture": fixture_id})

    if not data:
        return None

    stats = data.get("response", [])
    home_xg = away_xg = None

    for team_stats in stats:
        team_side = "home" if stats.index(team_stats) == 0 else "away"
        for stat in team_stats.get("statistics", []):
            if stat.get("type", "").lower() in ("expected goals", "expected_goals", "xg"):
                val = stat.get("value")
                if val is not None:
                    try:
                        val = float(val)
                    except (TypeError, ValueError):
                        val = None
                if team_side == "home":
                    home_xg = val
                else:
                    away_xg = val

    result = {
        "fixture_id": fixture_id,
        "home_xg":    home_xg,
        "away_xg":    away_xg,
        "source":     "api_football",
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    # Cache it
    cache[key] = result
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2))

    return result


def fetch_yesterdays_xg(results_list: list[dict]) -> list[dict]:
    """
    Fetch xG for all completed WC matches from yesterday.

    Parameters
    ----------
    results_list : list of match dicts from fetch_fixtures.get_finished_matches()
                   each must have 'match_id' key

    Returns list of xG dicts enriched with match context.
    """
    from datetime import timedelta
    yesterday = (date.today() - timedelta(days=1)).isoformat()

    yesterdays_matches = [
        m for m in results_list
        if m.get("date") == yesterday
    ]

    if not yesterdays_matches:
        logger.info("No matches from yesterday to fetch xG for")
        return []

    logger.info(f"Fetching xG for {len(yesterdays_matches)} yesterday's matches ...")
    xg_results = []

    for match in yesterdays_matches:
        fixture_id = match.get("match_id")
        if not fixture_id:
            continue
        xg = fetch_live_xg(fixture_id)
        if xg:
            xg.update({
                "home_team":  match.get("home_team"),
                "away_team":  match.get("away_team"),
                "date":       match.get("date"),
                "home_score": match.get("home_score"),
                "away_score": match.get("away_score"),
            })
            xg_results.append(xg)

    logger.info(f"Retrieved xG for {len(xg_results)}/{len(yesterdays_matches)} matches")
    return xg_results


def load_statsbomb_xg() -> "pd.DataFrame":
    """Load the cached StatsBomb historical WC xG parquet."""
    import pandas as pd
    dest = Path(config.CACHE_DIR) / "statsbomb_wc_xg.parquet"
    if not dest.exists():
        logger.warning("StatsBomb xG cache not found — run fetch_xg --historical first")
        return pd.DataFrame()
    return pd.read_parquet(dest)


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch xG data from StatsBomb and/or API-Football")
    parser.add_argument("--historical", action="store_true", help="Fetch StatsBomb WC 2018+2022 xG")
    parser.add_argument("--live",       action="store_true", help="Fetch yesterday's API-Football xG")
    parser.add_argument("--force",      action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    do_historical = args.historical or not args.live
    do_live       = args.live or not args.historical

    if do_historical:
        records = fetch_statsbomb_xg(force=args.force)
        print(f"\n{'─'*50}")
        print(f"StatsBomb historical WC xG: {len(records)} matches")
        for r in records[:3]:
            print(f"  {r['home_team']} {r['home_xg']:.2f} vs {r['away_xg']:.2f} {r['away_team']}  [{r['date']}]")
        print(f"{'─'*50}\n")

    if do_live:
        print("Live xG fetch requires match IDs from fetch_fixtures.")
        print("Run via daily_run.py or pass fixture IDs directly.")
