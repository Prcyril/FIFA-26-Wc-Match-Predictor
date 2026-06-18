"""
fetch_odds.py
─────────────
Fetches pre-match bookmaker odds from OddsPapi.

Why OddsPapi:
  - Free tier, cooldown-based (not credit-budget)
  - Includes Pinnacle (sharpest bookmaker — our calibration benchmark)
  - 350+ bookmakers, 1X2 + BTTS + totals markets

Endpoints:
  GET /v4/sports/soccer/odds        → today's pre-match odds
  GET /v4/sports/soccer/historical  → historical closing odds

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

BASE_URL = "https://api.oddspapi.io"

# Markets we pull (OddsPapi market slugs)
MARKETS = ["h2h", "totals", "btts"]

# Bookmakers we specifically track
PINNACLE_NAME = "Pinnacle"
TARGET_BOOKMAKERS = {"Pinnacle", "Bet365", "William Hill", "Betfair"}


def _headers() -> dict:
    key = config.ODDSPAPI_KEY
    if not key:
        raise ValueError("ODDSPAPI_KEY not set in config")
    return {"Authorization": f"Bearer {key}"}


def _get(endpoint: str, params: dict | None = None) -> dict | None:
    """GET with cooldown. Returns None on failure."""
    if not config.ODDSPAPI_KEY:
        logger.warning("ODDSPAPI_KEY not set — skipping odds fetch")
        return None

    url = f"{BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, headers=_headers(), params=params, timeout=15)
        resp.raise_for_status()
        time.sleep(config.ODDSPAPI_COOLDOWN)
        return resp.json()
    except requests.RequestException as e:
        logger.error(f"OddsPapi request failed [{endpoint}]: {e}")
        return None


def _load_cache() -> dict:
    dest = Path(config.CACHE_DIR) / "odds_cache.json"
    if dest.exists():
        return json.loads(dest.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    dest = Path(config.CACHE_DIR) / "odds_cache.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cache, indent=2, ensure_ascii=False))


def odds_to_implied_prob(home_odds: float, draw_odds: float, away_odds: float) -> dict:
    """
    Convert decimal odds to implied probabilities, removing the bookmaker vig
    via basic normalisation.

    Example:
        home=2.1, draw=3.4, away=3.6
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


def parse_odds_response(data: dict) -> list[dict]:
    """
    Parse OddsPapi response into a clean list of per-match odds dicts.

    Returns list of dicts with keys:
        match_id, home_team, away_team, date,
        implied_prob_home, implied_prob_draw, implied_prob_away, vig,
        pinnacle_prob_home, pinnacle_prob_draw, pinnacle_prob_away,
        market_confidence, bookmakers_count
    """
    from src.data.team_names import normalise

    results = []
    for event in data.get("data", []):
        home_team = normalise(event.get("home_team", ""))
        away_team = normalise(event.get("away_team", ""))
        event_date = event.get("commence_time", "")[:10]

        bookmakers = event.get("bookmakers", [])
        if not bookmakers:
            continue

        # Collect all 1X2 (h2h) markets
        all_home_odds, all_draw_odds, all_away_odds = [], [], []
        pinnacle_home = pinnacle_draw = pinnacle_away = None

        for bm in bookmakers:
            bm_name = bm.get("title", "")
            for market in bm.get("markets", []):
                if market.get("key") != "h2h":
                    continue
                outcomes = {o["name"]: o["price"] for o in market.get("outcomes", [])}
                h = outcomes.get(event.get("home_team"))
                d = outcomes.get("Draw")
                a = outcomes.get(event.get("away_team"))

                if h and d and a:
                    all_home_odds.append(h)
                    all_draw_odds.append(d)
                    all_away_odds.append(a)

                    if bm_name == PINNACLE_NAME:
                        pinnacle_home = h
                        pinnacle_draw = d
                        pinnacle_away = a

        if not all_home_odds:
            continue

        # Market consensus: median odds across all bookmakers
        import statistics
        med_home = statistics.median(all_home_odds)
        med_draw = statistics.median(all_draw_odds)
        med_away = statistics.median(all_away_odds)

        probs = odds_to_implied_prob(med_home, med_draw, med_away)
        pinnacle_probs = (
            odds_to_implied_prob(pinnacle_home, pinnacle_draw, pinnacle_away)
            if pinnacle_home else {}
        )

        # Market confidence: inverse of spread width (tighter = more confident)
        spread_width = max(all_home_odds) - min(all_home_odds)
        market_confidence = 1 / (spread_width + 0.01)  # avoid div by zero

        results.append({
            "match_id":             event.get("id"),
            "home_team":            home_team,
            "away_team":            away_team,
            "date":                 event_date,
            **probs,
            "pinnacle_prob_home":   pinnacle_probs.get("implied_prob_home"),
            "pinnacle_prob_draw":   pinnacle_probs.get("implied_prob_draw"),
            "pinnacle_prob_away":   pinnacle_probs.get("implied_prob_away"),
            "market_confidence":    round(market_confidence, 4),
            "bookmakers_count":     len(bookmakers),
            "has_pinnacle":         pinnacle_home is not None,
            "fetched_at":           datetime.now(timezone.utc).isoformat(),
        })

    return results


def fetch_todays_odds(target_date: str | None = None) -> list[dict]:
    """
    Fetch pre-match odds for today's (or a specific date's) WC matches.

    Parameters
    ----------
    target_date : YYYY-MM-DD string, defaults to today

    Returns list of parsed odds dicts. Also updates the odds cache.
    """
    if not config.USE_ODDS_FEATURES:
        logger.info("USE_ODDS_FEATURES=False — skipping odds fetch")
        return []

    target_date = target_date or date.today().isoformat()
    logger.info(f"Fetching WC 2026 odds for {target_date} ...")

    data = _get(
        "/v4/sports/soccer/odds",
        params={
            "tournamentName": "World Cup",
            "markets":        ",".join(MARKETS),
            "date":           target_date,
        }
    )

    if not data:
        logger.warning(f"No odds data returned for {target_date}")
        return []

    parsed = parse_odds_response(data)
    logger.info(f"Parsed odds for {len(parsed)} matches")

    # Update cache
    cache = _load_cache()
    for entry in parsed:
        key = f"{entry['date']}_{entry['home_team']}_vs_{entry['away_team']}"
        cache[key] = entry
    _save_cache(cache)

    return parsed


def get_cached_odds(home_team: str, away_team: str, match_date: str) -> dict | None:
    """
    Retrieve cached odds for a specific match.
    Returns None if not in cache.
    """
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

    Returns
    -------
    dict with:
        disagreement_home, disagreement_draw, disagreement_away,
        max_disagreement, flagged  (True if max > threshold)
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
        pinnacle_note = " [Pinnacle ✓]" if o.get("has_pinnacle") else ""
        print(
            f"  {o['home_team']} vs {o['away_team']}  |  "
            f"H:{o['implied_prob_home']:.0%} "
            f"D:{o['implied_prob_draw']:.0%} "
            f"A:{o['implied_prob_away']:.0%}"
            f"{pinnacle_note}"
        )
