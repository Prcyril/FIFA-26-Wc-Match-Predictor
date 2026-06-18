"""
tests/test_data_fetchers.py
────────────────────────────
Tests for data fetchers — especially graceful degradation when
API keys are missing or APIs are unavailable.

Run with: pytest tests/test_data_fetchers.py -v

All tests must pass without any API keys configured.
"""

import sys
import json
from pathlib import Path
import pandas as pd
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


class TestTeamNames:

    def test_exact_alias_normalised(self):
        from src.data.team_names import normalise
        assert normalise("USA") == "United States"

    def test_ivory_coast(self):
        from src.data.team_names import normalise
        assert normalise("Ivory Coast") == "Côte d'Ivoire"

    def test_korea_republic(self):
        from src.data.team_names import normalise
        assert normalise("Korea Republic") == "South Korea"

    def test_brasil(self):
        from src.data.team_names import normalise
        assert normalise("Brasil") == "Brazil"

    def test_deutschland(self):
        from src.data.team_names import normalise
        assert normalise("Deutschland") == "Germany"

    def test_turkiye(self):
        from src.data.team_names import normalise
        assert normalise("Türkiye") == "Turkey"

    def test_unknown_returns_unchanged(self):
        from src.data.team_names import normalise
        unknown = "TeamThatDoesNotExistInMapping_XYZ"
        result = normalise(unknown)
        assert result == unknown   # passes through unchanged

    def test_fuzzy_match(self):
        from src.data.team_names import fuzzy_match
        # Slight misspelling
        result = fuzzy_match("Cote D'Ivoire")
        assert result == "Côte d'Ivoire"

    def test_normalise_series(self):
        from src.data.team_names import normalise_series
        names = ["USA", "Brasil", "Deutschland"]
        result = normalise_series(names)
        assert result == ["United States", "Brazil", "Germany"]

    def test_get_all_wc_2026_teams_count(self):
        from src.data.team_names import get_all_wc_2026_teams
        teams = get_all_wc_2026_teams()
        assert len(teams) >= 40   # at least 40 known WC teams


class TestFetchResults:

    def test_download_or_cache(self):
        """Should return a DataFrame with required columns from cache or download."""
        from src.data.fetch_results import fetch_results
        df = fetch_results()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 10000
        required_cols = ["date","home_team","away_team","home_score","away_score","tournament"]
        for col in required_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_dates_are_timestamps(self):
        from src.data.fetch_results import fetch_results
        df = fetch_results()
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_no_null_scores(self):
        from src.data.fetch_results import fetch_results
        df = fetch_results()
        # After validation, no null scores should remain
        assert df["home_score"].isna().sum() == 0
        assert df["away_score"].isna().sum() == 0

    def test_team_names_normalised(self):
        from src.data.fetch_results import fetch_results
        df = fetch_results()
        # USA should be normalised to "United States"
        assert "USA" not in df["home_team"].values
        assert "United States" in df["home_team"].values or \
               "United States" in df["away_team"].values

    def test_get_wc_matches(self):
        from src.data.fetch_results import fetch_results, get_wc_matches
        df = fetch_results()
        wc = get_wc_matches(df)
        assert len(wc) > 200
        assert (wc["tournament"] == "FIFA World Cup").all()

    def test_get_competitive_matches(self):
        from src.data.fetch_results import fetch_results, get_competitive_matches
        df = fetch_results()
        comp = get_competitive_matches(df, since_year=2020)
        assert len(comp) > 0
        assert "Friendly" not in comp["tournament"].values

    def test_get_h2h(self):
        from src.data.fetch_results import fetch_results, get_h2h
        df = fetch_results()
        h2h = get_h2h(df, "Brazil", "Argentina")
        assert len(h2h) > 50
        # All rows must involve both teams
        mask = (
            ((h2h["home_team"] == "Brazil") & (h2h["away_team"] == "Argentina")) |
            ((h2h["home_team"] == "Argentina") & (h2h["away_team"] == "Brazil"))
        )
        assert mask.all()

    def test_shootouts_download_or_cache(self):
        from src.data.fetch_results import fetch_shootouts
        df = fetch_shootouts()
        assert isinstance(df, pd.DataFrame)
        assert len(df) > 100
        assert "winner" in df.columns


class TestFetchFixturesGraceful:

    def test_no_key_returns_none_not_error(self):
        """Should return None gracefully when API key missing, not raise."""
        from src.data.fetch_fixtures import fetch_fixtures
        import config
        original = config.FOOTBALL_DATA_ORG_KEY

        try:
            config.FOOTBALL_DATA_ORG_KEY = ""
            # Should not raise — may return None or cached data
            result = fetch_fixtures(force=False)
            # If no cache, result is None; if cache exists, returns dict
            assert result is None or isinstance(result, dict)
        finally:
            config.FOOTBALL_DATA_ORG_KEY = original

    def test_parse_fixtures_handles_empty(self):
        from src.data.fetch_fixtures import parse_fixtures
        result = parse_fixtures({"matches": []})
        assert result == []

    def test_get_finished_matches_empty(self):
        from src.data.fetch_fixtures import get_finished_matches
        result = get_finished_matches({"matches": []})
        assert result == []


class TestFetchOddsGraceful:

    def test_no_key_returns_empty_list(self):
        """Odds fetch should return [] without raising when key missing."""
        from src.data.fetch_odds import fetch_todays_odds
        import config
        original = config.ODDSPAPI_KEY

        try:
            config.ODDSPAPI_KEY = ""
            config.USE_ODDS_FEATURES = False
            result = fetch_todays_odds()
            assert result == []
        finally:
            config.ODDSPAPI_KEY = original
            config.USE_ODDS_FEATURES = bool(original)

    def test_odds_to_implied_prob_removes_vig(self):
        from src.data.fetch_odds import odds_to_implied_prob
        result = odds_to_implied_prob(2.10, 3.40, 3.60)
        # Probabilities should sum to exactly 1.0 after vig removal
        total = result["implied_prob_home"] + result["implied_prob_draw"] + result["implied_prob_away"]
        assert abs(total - 1.0) < 0.001

    def test_odds_to_implied_prob_vig_positive(self):
        from src.data.fetch_odds import odds_to_implied_prob
        result = odds_to_implied_prob(2.10, 3.40, 3.60)
        assert result["vig"] > 0   # bookmakers always have positive vig

    def test_cached_odds_retrieval(self, tmp_path, monkeypatch):
        from src.data.fetch_odds import get_cached_odds
        import config

        # Write a fake cache
        cache = {
            "2026-06-15_Brazil_vs_France": {
                "implied_prob_a": 0.45,
                "implied_prob_draw": 0.28,
                "implied_prob_b": 0.27,
                "has_pinnacle": False,
            }
        }
        cache_path = tmp_path / "odds_cache.json"
        cache_path.write_text(json.dumps(cache))

        monkeypatch.setattr(config, "CACHE_DIR", tmp_path)

        result = get_cached_odds("Brazil", "France", "2026-06-15")
        assert result is not None
        assert result["implied_prob_a"] == 0.45


class TestFetchELOSeed:

    def test_fallback_values_available(self):
        """Even without scraping, fallback ELO values should be available."""
        from src.data.fetch_elo_seed import FALLBACK_ELO
        assert len(FALLBACK_ELO) >= 30
        assert "Brazil" in FALLBACK_ELO
        assert "France" in FALLBACK_ELO
        assert "United States" in FALLBACK_ELO
        # Values should be reasonable ELO range
        for team, elo in FALLBACK_ELO.items():
            assert 1500 < elo < 2500, f"{team} has unreasonable ELO: {elo}"

    def test_get_elo_unknown_team_returns_prior(self):
        from src.data.fetch_elo_seed import get_elo
        elo = get_elo("UnknownTeam_XYZ", elo_ratings={})
        assert elo == 1750   # neutral prior

    def test_get_elo_known_team(self):
        from src.data.fetch_elo_seed import get_elo, FALLBACK_ELO
        elo = get_elo("Brazil", elo_ratings=FALLBACK_ELO)
        assert elo == FALLBACK_ELO["Brazil"]


class TestVenueMetadata:

    def test_venue_file_exists(self):
        path = ROOT / "data" / "raw" / "venue_metadata.json"
        assert path.exists(), "venue_metadata.json missing — should be committed to repo"

    def test_16_venues_loaded(self):
        from src.features.venue_features import load_venue_metadata
        meta = load_venue_metadata()
        assert len(meta.get("venues", [])) == 16

    def test_host_nations_correct(self):
        from src.features.venue_features import load_venue_metadata
        meta = load_venue_metadata()
        host_nations = set(meta.get("host_nations", []))
        assert host_nations == {"USA", "Mexico", "Canada"}

    def test_mexico_city_altitude_flagged(self):
        from src.features.venue_features import load_venue_metadata
        meta = load_venue_metadata()
        azteca = next((v for v in meta["venues"] if "Azteca" in v.get("name","")), None)
        assert azteca is not None
        assert azteca["altitude_flag"] is True
        assert azteca["altitude_m"] > 2000
