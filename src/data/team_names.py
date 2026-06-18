"""
team_names.py
─────────────
Single source of truth for team name normalisation across all data sources.

Problem: martj42 uses "United States", API-Football uses "USA",
football-data.org uses "United States of America". Every fetcher
passes team names through here before writing to disk.

Usage:
    from src.data.team_names import normalise, fuzzy_match
    clean = normalise("USA")           # → "United States"
    clean = fuzzy_match("Ivory Coast") # → "Côte d'Ivoire"
"""

import logging
from thefuzz import process

logger = logging.getLogger(__name__)

# ── Canonical name → list of known aliases ────────────────────────────────────
# Canonical name is always the martj42 spelling (most complete dataset).
_ALIASES: dict[str, list[str]] = {
    # Host nations
    "United States":        ["USA", "United States of America", "US", "USMNT", "USMNT"],
    "Mexico":               ["MEX", "México"],
    "Canada":               ["CAN"],

    # South America
    "Brazil":               ["Brasil", "BRA"],
    "Argentina":            ["ARG"],
    "Colombia":             ["COL"],
    "Uruguay":              ["URU"],
    "Ecuador":              ["ECU"],
    "Venezuela":            ["VEN"],
    "Paraguay":             ["PAR"],
    "Bolivia":              ["BOL"],
    "Peru":                 ["PER"],
    "Chile":                ["CHL"],

    # Europe
    "France":               ["FRA"],
    "Germany":              ["GER", "Deutschland"],
    "Spain":                ["ESP", "España"],
    "Bosnia and Herzegovina":   ["BIH", "Bosnia-Herzegovina", "Bosnia & Herzegovina"],
    "England":              ["ENG"],
    "Portugal":             ["POR"],
    "Netherlands":          ["NED", "Holland"],
    "Belgium":              ["BEL"],
    "Italy":                ["ITA"],
    "Switzerland":          ["SUI", "SWI"],
    "Croatia":              ["CRO"],
    "Serbia":               ["SRB"],
    "Denmark":              ["DEN"],
    "Austria":              ["AUT"],
    "Poland":               ["POL"],
    "Czech Republic":       ["CZE", "Czechia"],
    "Slovakia":             ["SVK"],
    "Hungary":              ["HUN"],
    "Scotland":             ["SCO"],
    "Wales":                ["WAL"],
    "Ukraine":              ["UKR"],
    "Turkey":               ["TUR", "Türkiye"],
    "Greece":               ["GRE"],
    "Sweden":               ["SWE"],
    "Norway":               ["NOR"],
    "Finland":              ["FIN"],
    "Romania":              ["ROM"],
    "Slovenia":             ["SVN"],
    "Albania":              ["ALB"],
    "Georgia":              ["GEO"],

    # Africa
    "Morocco":              ["MAR"],
    "Cape Verde":           ["Cape Verde Islands", "CPV"],
    "Senegal":              ["SEN"],
    "Nigeria":              ["NGA"],
    "Cameroon":             ["CMR"],
    "Ghana":                ["GHA"],
    "Egypt":                ["EGY"],
    "Côte d'Ivoire":        ["Ivory Coast", "CIV", "Cote d'Ivoire", "Cote dIvoire", "Côte d’Ivoire"],
    "Algeria":              ["ALG"],
    "Mali":                 ["MLI"],
    "Tunisia":              ["TUN"],
    "South Africa":         ["RSA", "ZAF"],
    "DR Congo":             ["Democratic Republic of Congo", "DRC", "Congo DR", "D.R. Congo"],
    "Zambia":               ["ZAM"],
    "Tanzania":             ["TAN"],
    "Uganda":               ["UGA"],
    "Kenya":                ["KEN"],
    "Ethiopia":             ["ETH"],
    "Angola":               ["ANG"],
    "Mozambique":           ["MOZ"],

    # Asia
    "Japan":                ["JPN"],
    "South Korea":          ["KOR", "Korea Republic"],
    "Iran":                 ["IRN"],
    "Saudi Arabia":         ["KSA", "KSA"],
    "Australia":            ["AUS"],
    "Qatar":                ["QAT"],
    "Uzbekistan":           ["UZB"],
    "Jordan":               ["JOR"],
    "Iraq":                 ["IRQ"],
    "Oman":                 ["OMA"],
    "United Arab Emirates": ["UAE"],
    "China":                ["CHN", "China PR"],
    "Indonesia":            ["IDN"],
    "Vietnam":              ["VIE"],
    "Thailand":             ["THA"],
    "India":                ["IND"],
    "Bahrain":              ["BHR"],
    "Palestine":            ["PLE"],
    "Syria":                ["SYR"],

    # CONCACAF
    "Costa Rica":           ["CRC"],
    "Panama":               ["PAN"],
    "Honduras":             ["HON"],
    "Jamaica":              ["JAM"],
    "El Salvador":          ["SLV"],
    "Guatemala":            ["GUA"],
    "Cuba":                 ["CUB"],
    "Trinidad and Tobago":  ["TRI", "T&T"],
    "Haiti":                ["HAI"],
    "Curaçao":              ["CUW", "Curacao"],

    # Oceania
    "New Zealand":          ["NZL"],
    "Fiji":                 ["FIJ"],
}

# ── Build reverse lookup: alias → canonical ───────────────────────────────────
_REVERSE: dict[str, str] = {}
for canonical, aliases in _ALIASES.items():
    _REVERSE[canonical.lower()] = canonical
    for alias in aliases:
        _REVERSE[alias.lower()] = canonical

# All canonical names for fuzzy matching
_ALL_CANONICAL = list(_ALIASES.keys())


def normalise(name: str) -> str:
    """
    Convert any known alias or variant to the canonical team name.
    Returns the input unchanged if not found (with a warning).

    Examples:
        normalise("USA")           → "United States"
        normalise("Ivory Coast")   → "Côte d'Ivoire"
        normalise("Korea Republic")→ "South Korea"
    """
    if not name:
        return name
    key = name.strip().lower()
    if key in _REVERSE:
        return _REVERSE[key]
    logger.warning(f"team_names: no exact match for '{name}' — try fuzzy_match()")
    return name


def fuzzy_match(name: str, threshold: int = 80) -> str:
    """
    Fuzzy-match a team name to the closest canonical name.
    Falls back to the input string if best score < threshold.

    Examples:
        fuzzy_match("Cote D'Ivoire") → "Côte d'Ivoire"
        fuzzy_match("United States") → "United States"
    """
    if not name:
        return name

    # Try exact first
    exact = normalise(name)
    if exact != name:
        return exact

    # Build a flat search space: all aliases + canonical names
    candidates = list(_REVERSE.keys())
    result, score = process.extractOne(name.lower(), candidates)
    if score >= threshold:
        canonical = _REVERSE[result]
        logger.debug(f"team_names: fuzzy '{name}' → '{canonical}' (score={score})")
        return canonical

    logger.warning(f"team_names: no fuzzy match for '{name}' (best score={score})")
    return name


def normalise_series(names) -> list[str]:
    """Normalise a list or pandas Series of team names."""
    return [normalise(n) for n in names]


def get_all_wc_2026_teams() -> list[str]:
    """
    Returns the list of 48 qualified teams for WC 2026 using canonical names.
    Update this list if/when final qualifications are confirmed.
    """
    return [
        # Group A
        "Algeria", "Argentina", "Austria", "Jordan",
        # Group B
        "Australia", "Paraguay", "Turkey", "United States",
        # Group C
        "Belgium", "Egypt", "Iran", "New Zealand",
        # Group D
        "Bosnia and Herzegovina", "Canada", "Qatar", "Switzerland",
        # Group E
        "Brazil", "Haiti", "Morocco", "Scotland",
        # Group F
        "Cape Verde", "Saudi Arabia", "Spain", "Uruguay",
        # Group G
        "Colombia", "DR Congo", "Portugal", "Uzbekistan",
        # Group H
        "Croatia", "England", "Ghana", "Panama",
        # Group I
        "Curaçao", "Ecuador", "Germany", "Ivory Coast",
        # Group J
        "Czech Republic", "Mexico", "South Africa", "South Korea",
        # Group K
        "France", "Iraq", "Norway", "Senegal",
        # Group L
        "Japan", "Netherlands", "Sweden", "Tunisia",
    ]


if __name__ == "__main__":
    # Quick sanity check
    test_cases = [
        ("USA", "United States"),
        ("Ivory Coast", "Côte d'Ivoire"),
        ("Korea Republic", "South Korea"),
        ("Deutschland", "Germany"),
        ("Brasil", "Brazil"),
        ("Türkiye", "Turkey"),
    ]
    print("Team name normalisation sanity check:")
    all_pass = True
    for raw, expected in test_cases:
        result = normalise(raw)
        status = "✓" if result == expected else "✗"
        if result != expected:
            all_pass = False
        print(f"  {status} normalise('{raw}') → '{result}' (expected '{expected}')")
    print("All tests passed ✓" if all_pass else "Some tests FAILED ✗")
