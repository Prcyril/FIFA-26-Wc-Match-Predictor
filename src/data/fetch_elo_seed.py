"""
fetch_elo_seed.py
─────────────────
One-time scraper for international ELO ratings from eloratings.net.
 
Run ONCE pre-tournament to seed starting ELO values for all 48 WC teams.
After that, elo.py takes over and updates ratings after each match.
 
Output: data/raw/elo_seed_values.csv
Columns: team, elo_rating, scraped_at
 
Usage:
    python -m src.data.fetch_elo_seed
    python -m src.data.fetch_elo_seed --force  # re-scrape even if cached
"""
 
import csv
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
 
import requests
from bs4 import BeautifulSoup
 
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config
 
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
 
ELO_URL = "https://www.eloratings.net/"
 
# Exact 48 WC 2026 teams confirmed from live match data (martj42, June 2026).
# Values from eloratings.net approximations — used when scraping fails.
# Note: martj42 uses "Ivory Coast" not "Côte d'Ivoire" — we store both spellings.
FALLBACK_ELO = {
    # Confirmed WC 2026 participants (48 teams)
    "Algeria":                  1831,
    "Argentina":                2187,
    "Australia":                1897,
    "Austria":                  1845,
    "Belgium":                  2008,
    "Bosnia and Herzegovina":   1790,
    "Brazil":                   2066,
    "Canada":                   1882,
    "Cape Verde":               1710,
    "Colombia":                 2059,
    "Croatia":                  1921,
    "Curaçao":                  1655,
    "Czech Republic":           1830,
    "DR Congo":                 1740,
    "Ecuador":                  1890,
    "Egypt":                    1782,
    "England":                  2088,
    "France":                   2128,
    "Germany":                  2021,
    "Ghana":                    1801,
    "Haiti":                    1670,
    "Iran":                     1851,
    "Iraq":                     1698,
    "Ivory Coast":              1828,    # martj42 spelling
    "Côte d'Ivoire":            1828,    # straight apostrophe (martj42 spelling)
    "Côte d’Ivoire":       1828,    # curly apostrophe (alternate spelling)
    "Japan":                    1940,
    "Jordan":                   1720,
    "Mexico":                   1948,
    "Morocco":                  1967,
    "Netherlands":              2033,
    "New Zealand":              1715,
    "Norway":                   1875,
    "Panama":                   1732,
    "Paraguay":                 1768,
    "Portugal":                 2045,
    "Qatar":                    1775,
    "Saudi Arabia":             1838,
    "Scotland":                 1842,
    "Senegal":                  1915,
    "South Africa":             1720,
    "South Korea":              1928,
    "Spain":                    2224,
    "Sweden":                   1895,
    "Switzerland":              1901,
    "Tunisia":                  1762,
    "Turkey":                   1822,
    "United States":            1951,
    "Uruguay":                  1944,
    "Uzbekistan":               1738,
}
 
# The 48 real WC 2026 teams (source: martj42 live match data, June 2026)
WC_2026_TEAMS = sorted(FALLBACK_ELO.keys() - {"Côte d'Ivoire"})  # dedupe alias
 
 
def scrape_elo_ratings() -> dict[str, int]:
    """
    Attempt to scrape current ELO ratings from eloratings.net.
    Falls back to FALLBACK_ELO if scraping fails or is blocked.
    """
    from src.data.team_names import fuzzy_match
 
    logger.info(f"Attempting to scrape ELO ratings from {ELO_URL} ...")
 
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            )
        }
        resp = requests.get(ELO_URL, headers=headers, timeout=20)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.warning(f"Could not reach {ELO_URL}: {e}")
        logger.info("Using built-in fallback ELO values (all 48 WC 2026 teams covered)")
        return FALLBACK_ELO.copy()
 
    soup = BeautifulSoup(resp.text, "lxml")
    scraped: dict[str, int] = {}
 
    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if len(cells) < 3:
                continue
            try:
                rank_text = cells[0].get_text(strip=True)
                team_text = cells[1].get_text(strip=True)
                elo_text  = cells[2].get_text(strip=True).replace(",", "")
 
                if not rank_text.isdigit():
                    continue
                elo_val = int(elo_text)
                if not (1000 < elo_val < 2500):
                    continue
 
                canonical = fuzzy_match(team_text, threshold=75)
                scraped[canonical] = elo_val
 
            except (ValueError, IndexError):
                continue
 
    if len(scraped) < 20:
        logger.warning(
            f"Scraper only found {len(scraped)} ratings — "
            "eloratings.net may have changed layout or blocked the request. "
            "Merging with built-in fallback values."
        )
        # Fallback is base; any live scraped values override it
        merged = FALLBACK_ELO.copy()
        merged.update(scraped)
        return merged
 
    # Live scrape succeeded — still merge fallback for any missing teams
    merged = FALLBACK_ELO.copy()
    merged.update(scraped)
    logger.info(f"Scraped {len(scraped)} live ratings, merged with fallback → {len(merged)} total")
    return merged
 
 
def fetch_elo_seed(force: bool = False) -> dict[str, int]:
    """
    Get ELO seed values. Uses cache if valid, otherwise scrapes/falls back.
 
    Returns dict: team_name → elo_rating (all 48 WC 2026 teams guaranteed)
    Also writes to data/raw/elo_seed_values.csv
    """
    dest = Path(config.RAW_DIR) / "elo_seed_values.csv"
 
    if dest.exists() and not force:
        ratings = {}
        with open(dest, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    ratings[row["team"]] = int(row["elo_rating"])
                except (KeyError, ValueError):
                    pass
 
        # Fewer than 20 entries = corrupt/empty cache from a previous failed scrape
        if len(ratings) >= 20:
            logger.info(f"Loaded {len(ratings)} ELO ratings from cache ({dest})")
            return ratings
        else:
            logger.warning(
                f"Cache only has {len(ratings)} entries — re-fetching"
            )
 
    ratings = scrape_elo_ratings()
 
    # Save
    dest.parent.mkdir(parents=True, exist_ok=True)
    scraped_at = datetime.now(timezone.utc).isoformat()
    with open(dest, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["team", "elo_rating", "scraped_at"])
        writer.writeheader()
        for team, elo in sorted(ratings.items(), key=lambda x: -x[1]):
            writer.writerow({"team": team, "elo_rating": elo, "scraped_at": scraped_at})
 
    logger.info(f"Saved {len(ratings)} ELO ratings → {dest}")
    return ratings
 
 
def get_elo(team: str, elo_ratings: dict[str, int] | None = None) -> int:
    """Return ELO for a team. Falls back to 1750 neutral prior if not found."""
    if elo_ratings is None:
        elo_ratings = fetch_elo_seed()
 
    from src.data.team_names import normalise
    # Try canonical name first, then raw name
    canonical = normalise(team)
    elo = elo_ratings.get(canonical) or elo_ratings.get(team)
 
    if elo is None:
        logger.warning(f"No ELO for '{canonical}' — using neutral prior 1750")
        return 1750
 
    return elo
 
 
# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fetch ELO seed ratings")
    parser.add_argument("--force", action="store_true", help="Force re-fetch even if cached")
    args = parser.parse_args()
 
    ratings = fetch_elo_seed(force=args.force)
 
    print(f"\n{'─'*45}")
    print(f"ELO ratings loaded: {len(ratings)} teams")
    print(f"{'─'*45}")
    print("Top 15:")
    for team, elo in sorted(ratings.items(), key=lambda x: -x[1])[:15]:
        print(f"  {team:<30} {elo}")
    print()
 
    # Check against actual WC 2026 teams from live match data
    real_wc_teams = [
        "Algeria","Argentina","Australia","Austria","Belgium",
        "Bosnia and Herzegovina","Brazil","Canada","Cape Verde",
        "Colombia","Croatia","Curaçao","Czech Republic","DR Congo",
        "Ecuador","Egypt","England","France","Germany","Ghana",
        "Haiti","Iran","Iraq","Ivory Coast","Japan","Jordan",
        "Mexico","Morocco","Netherlands","New Zealand","Norway",
        "Panama","Paraguay","Portugal","Qatar","Saudi Arabia",
        "Scotland","Senegal","South Africa","South Korea","Spain",
        "Sweden","Switzerland","Tunisia","Turkey","United States",
        "Uruguay","Uzbekistan",
    ]
 
    missing = [t for t in real_wc_teams if t not in ratings]
    if missing:
        print(f"WARNING: Missing ELO for {len(missing)} WC teams (will use 1750 prior):")
        for t in missing:
            print(f"  - {t}")
    else:
        print(f"All 48 WC 2026 teams have ELO ratings ✓")
 