"""
fetch_odds.py
─────────────
Fetches pre-match bookmaker odds from OddsPapi.

Why OddsPapi:
  - Free tier, cooldown-based (not credit-budget)
  - Includes Pinnacle (sharpest bookmaker — our calibration benchmark)

API facts (verified against live docs + test calls):
  - Base URL: https://api.oddspapi.io
  - Auth: apiKey as query parameter (NOT a Bearer header)
  - Fixtures with team names: GET /v4/fixtures?tournamentId=16
  - Odds: GET /v4/odds-by-tournaments?tournamentIds=16&bookmaker=<name>
    → requires exactly one bookmaker per call
  - WC 2026 tournament ID: 16 (slug: world-cup, international category)
  - Market 101 = 1X2 moneyline; outcome 101=home, 102=draw, 103=away
  - Price lives at: markets['101']['outcomes']['<id>']['players']['0']['price']

Output:
  data/cache/odds_cache.json  — timestamped cache, keyed by match_id

Usage:
    python -m src.data.fetch_odds              # fetch today's WC matches
    python -m src.data.fetch_odds --date 2026-06-20  # specific date
"""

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

BASE_URL         = "https://api.oddspapi.io"
WC_TOURNAMENT_ID = 16          # OddsPapi ID for FIFA World Cup (slug: world-cup)
MARKET_1X2       = "101"       # moneyline market ID
OUTCOME_HOME     = "101"       # home win outcome ID
OUTCOME_DRAW     = "102"       # draw outcome ID
OUTCOME_AWAY     = "103"       # away win outcome ID
PINNACLE_SLUG    = "pinnacle"
TARGET_BOOKMAKERS = ["pinnacle", "bet365"]   # fetch one at a time; pinnacle is primary


def _get(endpoint: str, params: dict | None = None) -> dict | list | None:
    """GET with cooldown and apiKey auth. Returns parsed JSON or None on failure."""
    if not config.ODDSPAPI_KEY:
        logger.warning("ODDSPAPI_KEY not set — skipping odds fetch")
        return None

    url = f"{BASE_URL}{endpoint}"
    all_params = {"apiKey": config.ODDSPAPI_KEY}
    if params:
        all_params.update(params)

    try:
        resp = requests.get(url, params=all_params, timeout=15)
        resp.raise_for_status()
        time.sleep(config.ODDSPAPI_COOLDOWN)
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"OddsPapi request failed [{endpoint}]: {e}")
        return None


def _load_cache() -> dict:
    dest = Path(config.CACHE_DIR) / "odds_cache.json"
    if dest.exists() and dest.stat().st_size > 0:
        return json.loads(dest.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    dest = Path(config.CACHE_DIR) / "odds_cache.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cache, indent=2, ensure_ascii=False))


def odds_to_implied_prob(home_odds: float, draw_odds: float, away_odds: float) -> dict:
    """
    Convert decimal odds to vig-removed implied probabilities.

    Example: home=2.1, draw=3.4, away=3.6
        raw = [0.476, 0.294, 0.278] → sum = 1.048 (4.8% vig)
        normalised = [0.454, 0.281, 0.265] → sum = 1.000
    """
    try:
        raw = [1 / home_odds, 1 / draw_odds, 1 / away_odds]
        total = sum(raw)
        normalised = [p / total for p in raw]
        return {
            "implied_prob_home": round(normalised[0], 4),
            "implied_prob_draw": round(normalised[1], 4),
            "implied_prob_away": round(normalised[2], 4),
            "vig":               round(total - 1.0, 4),
        }
    except (TypeError, ZeroDivisionError):
        return {
            "implied_prob_home": None,
            "implied_prob_draw": None,
            "implied_prob_away": None,
            "vig":               None,
        }


def _extract_1x2_price(markets: dict, outcome_id: str) -> float | None:
    """Extract a single price from the nested OddsPapi market structure."""
    try:
        return markets[MARKET_1X2]["outcomes"][outcome_id]["players"]["0"]["price"]
    except (KeyError, TypeError):
        return None


def fetch_wc_fixtures() -> dict[str, dict]:
    """
    Fetch all WC 2026 fixtures from OddsPapi with team names.

    Returns dict of fixtureId → {home_team, away_team, date, fixtureId}
    """
    from src.data.team_names import normalise

    data = _get("/v4/fixtures", params={"tournamentId": WC_TOURNAMENT_ID})
    if not data:
        return {}

    fixtures = data if isinstance(data, list) else data.get("data", [])
    result = {}
    for f in fixtures:
        fid        = f.get("fixtureId")
        home_name  = f.get("participant1Name", "")
        away_name  = f.get("participant2Name", "")
        start_time = f.get("startTime", "")
        match_date = start_time[:10] if start_time else ""

        if fid and home_name and away_name:
            result[fid] = {
                "fixtureId":  fid,
                "home_team":  normalise(home_name),
                "away_team":  normalise(away_name),
                "date":       match_date,
            }

    logger.info(f"Loaded {len(result)} WC fixtures from OddsPapi")
    return result


def fetch_odds_for_bookmaker(bookmaker: str) -> dict[str, dict]:
    """
    Fetch 1X2 odds for WC 2026 from a single bookmaker.

    Returns dict of fixtureId → {home_odds, draw_odds, away_odds}
    """
    data = _get(
        "/v4/odds-by-tournaments",
        params={
            "tournamentIds": WC_TOURNAMENT_ID,
            "bookmaker":     bookmaker,
        }
    )
    if not data:
        return {}

    fixtures = data if isinstance(data, list) else data.get("data", [])
    result = {}
    for f in fixtures:
        fid     = f.get("fixtureId")
        markets = f.get("bookmakerOdds", {}).get(bookmaker, {}).get("markets", {})

        if MARKET_1X2 not in markets:
            continue

        home_odds = _extract_1x2_price(markets, OUTCOME_HOME)
        draw_odds = _extract_1x2_price(markets, OUTCOME_DRAW)
        away_odds = _extract_1x2_price(markets, OUTCOME_AWAY)

        if home_odds and draw_odds and away_odds:
            result[fid] = {
                "home_odds": home_odds,
                "draw_odds": draw_odds,
                "away_odds": away_odds,
            }

    logger.info(f"  {bookmaker}: {len(result)} fixtures with 1X2 odds")
    return result


def fetch_todays_odds(target_date: str | None = None) -> list[dict]:
    """
    Fetch pre-match Pinnacle odds for today's (or a specific date's) WC matches.

    Parameters
    ----------
    target_date : YYYY-MM-DD string, defaults to today

    Returns list of parsed odds dicts. Also updates the odds cache.
    """
    if not config.USE_ODDS_FEATURES:
        logger.info("USE_ODDS_FEATURES=False — skipping odds fetch")
        return []

    target_date = target_date or date.today().isoformat()
    logger.info(f"Fetching WC 2026 Pinnacle odds for {target_date} ...")

    # Step 1: get fixture metadata (team names + dates)
    fixture_map = fetch_wc_fixtures()
    if not fixture_map:
        logger.warning("Could not fetch fixture list from OddsPapi")
        return []

    # Step 2: get Pinnacle 1X2 odds
    pinnacle_odds = fetch_odds_for_bookmaker(PINNACLE_SLUG)

    # Step 3: assemble per-match results for the target date
    results = []
    for fid, fixture in fixture_map.items():
        if fixture["date"] != target_date:
            continue

        pin = pinnacle_odds.get(fid)
        if not pin:
            continue

        probs = odds_to_implied_prob(pin["home_odds"], pin["draw_odds"], pin["away_odds"])
        spread_width = pin["home_odds"] - pin["away_odds"]
        market_confidence = 1 / (abs(spread_width) + 0.01)

        results.append({
            "match_id":           fid,
            "home_team":          fixture["home_team"],
            "away_team":          fixture["away_team"],
            "date":               fixture["date"],
            **probs,
            "pinnacle_prob_home": probs["implied_prob_home"],
            "pinnacle_prob_draw": probs["implied_prob_draw"],
            "pinnacle_prob_away": probs["implied_prob_away"],
            "market_confidence":  round(market_confidence, 4),
            "bookmakers_count":   1,
            "has_pinnacle":       True,
            "fetched_at":         datetime.now(timezone.utc).isoformat(),
        })

    logger.info(f"Parsed Pinnacle odds for {len(results)} matches on {target_date}")

    # Update cache
    cache = _load_cache()
    for entry in results:
        key = f"{entry['date']}_{entry['home_team']}_vs_{entry['away_team']}"
        cache[key] = entry
    _save_cache(cache)

    return results


def get_cached_odds(home_team: str, away_team: str, match_date: str) -> dict | None:
    """Retrieve cached odds for a specific match. Returns None if not in cache."""
    cache = _load_cache()
    key = f"{match_date}_{home_team}_vs_{away_team}"
    return cache.get(key)


def compute_market_disagreement(
    our_prob_home: float,
    our_prob_draw: float,
    our_prob_away: float,
    odds_data: dict,
) -> dict:
    """
    Compare our model's probabilities against Pinnacle's sharp line.

    Returns dict with disagreement per outcome and a flagged bool.
    """
    if not odds_data or not odds_data.get("has_pinnacle"):
        return {
            "disagreement_home":  None,
            "disagreement_draw":  None,
            "disagreement_away":  None,
            "max_disagreement":   None,
            "flagged":            False,
        }

    d_home = abs(our_prob_home - (odds_data.get("pinnacle_prob_home") or 0))
    d_draw = abs(our_prob_draw - (odds_data.get("pinnacle_prob_draw") or 0))
    d_away = abs(our_prob_away - (odds_data.get("pinnacle_prob_away") or 0))
    max_d  = max(d_home, d_draw, d_away)

    return {
        "disagreement_home": round(d_home, 4),
        "disagreement_draw": round(d_draw, 4),
        "disagreement_away": round(d_away, 4),
        "max_disagreement":  round(max_d, 4),
        "flagged":           max_d > config.MARKET_DISAGREEMENT_FLAG_THRESHOLD,
    }


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch WC 2026 bookmaker odds from OddsPapi")
    parser.add_argument("--date", default=None, help="Date to fetch odds for (YYYY-MM-DD)")
    args = parser.parse_args()

    odds = fetch_todays_odds(target_date=args.date)

    print(f"\n{'─'*60}")
    print(f"Odds fetched: {len(odds)} matches")
    print(f"{'─'*60}")
    for o in odds:
        print(
            f"  {o['home_team']} vs {o['away_team']}  |  "
            f"H:{o['implied_prob_home']:.0%} "
            f"D:{o['implied_prob_draw']:.0%} "
            f"A:{o['implied_prob_away']:.0%}"
            " [Pinnacle ✓]"
        )
