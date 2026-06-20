"""
venue_features.py
─────────────────
Venue and logistics features.

Key factors:
  - Host nation advantage (USA/Mexico/Canada play "at home")
  - Altitude (Mexico City = 2216m, significant aerobic impact)
  - Climate similarity (teams from tropical climates vs oceanic)
  - Days rest between matches (compresses in knockout rounds)
  - Travel distance (European teams travelling farther to Americas)
  - Continent advantage (CONCACAF teams more adapted to venues)

Reads from:
  data/raw/venue_metadata.json  — static stadium data (built in Phase 1)

Output columns:
  host_nation_a          1 if team_a is playing in their own country
  host_nation_b          1 if team_b is playing in their own country
  altitude_flag          1 if match is at high altitude venue (Mexico City)
  altitude_m             actual altitude in metres
  continent_advantage_a  1 if team_a's confederation typically plays in Americas
  continent_advantage_b
  days_rest_a            days since team_a's last match (None if first match)
  days_rest_b
  rest_advantage_a       days_rest_a - days_rest_b (positive = team_a more rested)
  travel_distance_a      estimated km team_a travelled to venue (0 for host nations)
  travel_distance_b
  travel_disadvantage_a  1 if team_a travelled > 8000km to the venue
  travel_disadvantage_b
  climate_match_a        1 if venue climate similar to team_a's typical home climate
  climate_match_b
"""

import json
import logging
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

# Approximate home country coordinates for WC 2026 teams
# lat, lon of capital / main football centre
TEAM_HOME_COORDS = {
    "United States":  (38.9, -77.0),
    "Mexico":         (19.4, -99.1),
    "Canada":         (45.4, -75.7),
    "Brazil":         (-15.8, -47.9),
    "Argentina":      (-34.6, -58.4),
    "France":         (48.9, 2.3),
    "Germany":        (52.5, 13.4),
    "Spain":          (40.4, -3.7),
    "England":        (51.5, -0.1),
    "Portugal":       (38.7, -9.1),
    "Netherlands":    (52.4, 4.9),
    "Belgium":        (50.8, 4.4),
    "Italy":          (41.9, 12.5),
    "Morocco":        (34.0, -6.8),
    "Senegal":        (14.7, -17.4),
    "Nigeria":        (9.1, 7.5),
    "Côte d'Ivoire":  (5.3, -4.0),
    "Ghana":          (5.6, -0.2),
    "Egypt":          (30.0, 31.2),
    "South Africa":   (-25.7, 28.2),
    "Algeria":        (36.7, 3.0),
    "Tunisia":        (36.8, 10.2),
    "Cameroon":       (3.9, 11.5),
    "Japan":          (35.7, 139.7),
    "South Korea":    (37.6, 126.9),
    "Iran":           (35.7, 51.4),
    "Saudi Arabia":   (24.7, 46.7),
    "Australia":      (-33.9, 151.2),
    "Qatar":          (25.3, 51.5),
    "Uzbekistan":     (41.3, 69.2),
    "Colombia":       (4.7, -74.1),
    "Uruguay":        (-34.9, -56.2),
    "Ecuador":        (-0.2, -78.5),
    "Venezuela":      (10.5, -66.9),
    "Paraguay":       (-25.3, -57.6),
    "Peru":           (-12.0, -77.0),
    "Chile":          (-33.5, -70.6),
    "Bolivia":        (-16.5, -68.1),
    "Costa Rica":     (9.9, -84.1),
    "Panama":         (9.0, -79.5),
    "Honduras":       (14.1, -87.2),
    "Jamaica":        (18.0, -76.8),
    "El Salvador":    (13.7, -89.2),
    "Guatemala":      (14.6, -90.5),
    "Cuba":           (23.1, -82.4),
    "Haiti":          (18.5, -72.3),
    "Trinidad and Tobago": (10.7, -61.5),
    "Curaçao":        (12.1, -69.0),
    "New Zealand":    (-36.9, 174.8),
    "Fiji":           (-18.1, 178.4),
    "Serbia":         (44.8, 20.5),
    "Croatia":        (45.8, 16.0),
    "Denmark":        (55.7, 12.6),
    "Austria":        (48.2, 16.4),
    "Poland":         (52.2, 21.0),
    "Czech Republic": (50.1, 14.4),
    "Slovakia":       (48.1, 17.1),
    "Switzerland":    (46.9, 7.4),
    "Turkey":         (39.9, 32.9),
    "Ukraine":        (50.5, 30.5),
    "Sweden":         (59.3, 18.1),
    "Norway":         (59.9, 10.7),
    "Scotland":       (55.9, -3.2),
    "Wales":          (51.5, -3.2),
    "Greece":         (37.9, 23.7),
    "Hungary":        (47.5, 19.0),
    "Romania":        (44.4, 26.1),
    "Albania":        (41.3, 19.8),
    "Georgia":        (41.7, 44.8),
    "Slovenia":       (46.1, 14.5),
    "Jordan":         (31.9, 35.9),
    "Iraq":           (33.3, 44.4),
    "Bahrain":        (26.2, 50.6),
    "Palestine":      (31.8, 35.2),
    "Syria":          (33.5, 36.3),
    "Indonesia":      (-6.2, 106.8),
    "Vietnam":        (21.0, 105.8),
    "Thailand":       (13.8, 100.5),
    "China":          (39.9, 116.4),
    "India":          (28.6, 77.2),
    "Lebanon":        (33.9, 35.5),
}

# Confederation → Americas adaptation score (0-1, higher = more adapted to WC venues)
CONFEDERATION_AMERICAS_ADAPT = {
    "CONCACAF":  1.0,   # USA, Mexico, Canada = literal home nation
    "CONMEBOL":  0.7,   # South America — similar climate, nearby
    "UEFA":      0.2,
    "CAF":       0.3,   # Africa — warmer climates, some adaptation
    "AFC":       0.2,
    "OFC":       0.3,
}

TEAM_CONFEDERATION = {
    # CONCACAF
    "United States": "CONCACAF", "Mexico": "CONCACAF", "Canada": "CONCACAF",
    "Costa Rica": "CONCACAF", "Panama": "CONCACAF", "Honduras": "CONCACAF",
    "Jamaica": "CONCACAF", "El Salvador": "CONCACAF", "Guatemala": "CONCACAF",
    "Cuba": "CONCACAF", "Haiti": "CONCACAF", "Trinidad and Tobago": "CONCACAF",
    "Curaçao": "CONCACAF",
    # CONMEBOL
    "Brazil": "CONMEBOL", "Argentina": "CONMEBOL", "Colombia": "CONMEBOL",
    "Uruguay": "CONMEBOL", "Ecuador": "CONMEBOL", "Venezuela": "CONMEBOL",
    "Paraguay": "CONMEBOL", "Peru": "CONMEBOL", "Chile": "CONMEBOL",
    "Bolivia": "CONMEBOL",
    # UEFA
    "France": "UEFA", "Germany": "UEFA", "Spain": "UEFA", "England": "UEFA",
    "Portugal": "UEFA", "Netherlands": "UEFA", "Belgium": "UEFA", "Italy": "UEFA",
    "Switzerland": "UEFA", "Croatia": "UEFA", "Serbia": "UEFA", "Denmark": "UEFA",
    "Austria": "UEFA", "Poland": "UEFA", "Czech Republic": "UEFA",
    "Slovakia": "UEFA", "Hungary": "UEFA", "Scotland": "UEFA", "Wales": "UEFA",
    "Ukraine": "UEFA", "Turkey": "UEFA", "Greece": "UEFA", "Sweden": "UEFA",
    "Norway": "UEFA", "Romania": "UEFA", "Albania": "UEFA", "Georgia": "UEFA",
    "Slovenia": "UEFA",
    # CAF
    "Morocco": "CAF", "Senegal": "CAF", "Nigeria": "CAF", "Côte d'Ivoire": "CAF",
    "Ghana": "CAF", "Egypt": "CAF", "South Africa": "CAF", "Algeria": "CAF",
    "Tunisia": "CAF", "Cameroon": "CAF", "Democratic Republic of Congo": "CAF",
    "Mali": "CAF", "Guinea": "CAF",
    # AFC
    "Japan": "AFC", "South Korea": "AFC", "Iran": "AFC", "Saudi Arabia": "AFC",
    "Australia": "AFC", "Qatar": "AFC", "Uzbekistan": "AFC", "Jordan": "AFC",
    "Iraq": "AFC", "Bahrain": "AFC", "China": "AFC", "Indonesia": "AFC",
    "Vietnam": "AFC", "Syria": "AFC", "Palestine": "AFC", "Lebanon": "AFC",
    # OFC
    "New Zealand": "OFC", "Fiji": "OFC",
}

# Climate zones that are "similar" for different team confederations
CLIMATE_SIMILARITY = {
    "tropical":           {"CONMEBOL", "CAF", "AFC", "CONCACAF"},
    "humid_subtropical":  {"CONMEBOL", "CAF", "CONCACAF"},
    "humid_continental":  {"UEFA", "CONMEBOL"},
    "semi_arid":          {"CAF", "AFC"},
    "subtropical_highland": {"CONMEBOL", "CAF"},
    "mediterranean":      {"UEFA", "CAF"},
    "oceanic":            {"UEFA", "OFC"},
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two lat/lon points in km."""
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return 2 * R * math.asin(math.sqrt(a))


def load_venue_metadata() -> dict:
    """Load venue metadata from static JSON."""
    path = Path(config.RAW_DIR) / "venue_metadata.json"
    if not path.exists() or path.stat().st_size == 0:
        logger.warning("venue_metadata.json not found or empty")
        return {}
    return json.loads(path.read_text())


def get_venue(venue_city: str, metadata: dict) -> dict | None:
    """Find venue metadata by city name (case-insensitive partial match)."""
    if not venue_city or not metadata:
        return None
    for v in metadata.get("venues", []):
        if venue_city.lower() in v.get("city", "").lower():
            return v
    return None


def calc_travel_distance(team: str, venue: dict) -> float:
    """Estimate travel distance in km from team's home to venue."""
    home_coords = TEAM_HOME_COORDS.get(team)
    if not home_coords or not venue:
        return 5000.0   # neutral prior = ~medium distance

    venue_lat = venue.get("lat", 0)
    venue_lon = venue.get("lon", 0)

    return _haversine_km(home_coords[0], home_coords[1], venue_lat, venue_lon)


def calc_climate_match(team: str, venue: dict) -> int:
    """Return 1 if team's confederation is adapted to venue climate, else 0."""
    if not venue:
        return 0
    climate_zone = venue.get("climate_zone", "")
    confed = TEAM_CONFEDERATION.get(team, "UEFA")
    similar_confeds = CLIMATE_SIMILARITY.get(climate_zone, set())
    return int(confed in similar_confeds)


def get_venue_features(
    team_a: str,
    team_b: str,
    venue_city: str,
    match_date: pd.Timestamp,
    last_match_date_a: pd.Timestamp | None = None,
    last_match_date_b: pd.Timestamp | None = None,
    venue_metadata: dict | None = None,
) -> dict:
    """
    Compute venue and logistics features for a match.

    Parameters
    ----------
    team_a, team_b        : canonical team names
    venue_city            : match venue city (e.g. "Mexico City", "Los Angeles")
    match_date            : match date
    last_match_date_a/b   : date of each team's previous match (for rest days)
    venue_metadata        : pre-loaded venue dict (loads from disk if None)

    Returns
    -------
    dict of venue/logistics features
    """
    if venue_metadata is None:
        venue_metadata = load_venue_metadata()

    venue = get_venue(venue_city, venue_metadata)
    host_nations = venue_metadata.get("host_nations", ["USA", "Mexico", "Canada"])

    # Host nation
    confed_a = TEAM_CONFEDERATION.get(team_a, "")
    confed_b = TEAM_CONFEDERATION.get(team_b, "")

    # Check host nation via team membership and venue country
    venue_country = venue.get("host_nation", "") if venue else ""
    host_nation_a = int(
        team_a in ("United States", "Mexico", "Canada") and
        venue_country in ("USA", "Mexico", "Canada")
    )
    host_nation_b = int(
        team_b in ("United States", "Mexico", "Canada") and
        venue_country in ("USA", "Mexico", "Canada")
    )

    # Altitude
    altitude_m    = venue.get("altitude_m", 0) if venue else 0
    altitude_flag = int(venue.get("altitude_flag", False)) if venue else 0

    # Continent advantage
    cont_adv_a = CONFEDERATION_AMERICAS_ADAPT.get(confed_a, 0.2)
    cont_adv_b = CONFEDERATION_AMERICAS_ADAPT.get(confed_b, 0.2)

    # Days rest
    days_rest_a = (match_date - last_match_date_a).days if last_match_date_a else None
    days_rest_b = (match_date - last_match_date_b).days if last_match_date_b else None

    # Default rest (first match of tournament = 7 days rest typically)
    rest_a = days_rest_a if days_rest_a is not None else 7
    rest_b = days_rest_b if days_rest_b is not None else 7
    rest_advantage_a = rest_a - rest_b

    # Travel distance
    dist_a = calc_travel_distance(team_a, venue) if venue else 5000.0
    dist_b = calc_travel_distance(team_b, venue) if venue else 5000.0

    # Climate match
    climate_a = calc_climate_match(team_a, venue)
    climate_b = calc_climate_match(team_b, venue)

    return {
        "host_nation_a":        host_nation_a,
        "host_nation_b":        host_nation_b,
        "altitude_flag":        altitude_flag,
        "altitude_m":           altitude_m,
        "continent_advantage_a": round(cont_adv_a, 2),
        "continent_advantage_b": round(cont_adv_b, 2),
        "continent_adv_diff":    round(cont_adv_a - cont_adv_b, 2),
        "days_rest_a":          rest_a,
        "days_rest_b":          rest_b,
        "rest_advantage_a":     rest_advantage_a,
        "travel_distance_a":    round(dist_a),
        "travel_distance_b":    round(dist_b),
        "travel_disadvantage_a": int(dist_a > 8000),
        "travel_disadvantage_b": int(dist_b > 8000),
        "travel_diff":          round(dist_b - dist_a),   # positive = team_b travelled more
        "climate_match_a":      climate_a,
        "climate_match_b":      climate_b,
    }


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    metadata = load_venue_metadata()

    print("\nVenue feature sanity check\n")
    print(f"Venues loaded: {len(metadata.get('venues', []))}")
    print()

    test_cases = [
        ("Mexico", "South Africa",  "Mexico City",      "2026-06-11"),
        ("France", "Senegal",       "East Rutherford",  "2026-06-16"),
        ("Brazil", "Morocco",       "Los Angeles",      "2026-06-13"),
        ("Japan",  "Germany",       "Mexico City",      "2026-06-17"),
        ("England","Panama",        "East Rutherford",  "2026-06-27"),
    ]

    for a, b, city, date_str in test_cases:
        f = get_venue_features(a, b, city, pd.Timestamp(date_str), venue_metadata=metadata)
        print(
            f"  {a:<15} vs {b:<15} @ {city:<20} | "
            f"host_a={f['host_nation_a']}  "
            f"alt={f['altitude_flag']}({f['altitude_m']}m)  "
            f"rest={f['rest_advantage_a']:+d}d  "
            f"dist_a={f['travel_distance_a']:,}km  "
            f"dist_b={f['travel_distance_b']:,}km"
        )
