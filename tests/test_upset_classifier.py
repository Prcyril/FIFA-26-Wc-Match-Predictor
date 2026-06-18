"""
tests/test_upset_classifier.py
───────────────────────────────
Unit tests for the upset classifier.

Run with: pytest tests/test_upset_classifier.py -v
"""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.simulation.upset_classifier import classify_result, classify_matchday, summarise_tournament_upsets

# Shared ELO state for tests
ELO = {
    "Strong":   2100.0,
    "Weak":     1700.0,
    "Equal_A":  1900.0,
    "Equal_B":  1895.0,
    "Spain":    2050.0,
    "Morocco":  1900.0,
    "Argentina": 2100.0,
    "Saudi Arabia": 1820.0,
    "Brazil":   2070.0,
    "Cameroon": 1750.0,
    "Germany":  2010.0,
    "Japan":    1910.0,
    "France":   2100.0,
    "England":  2000.0,
}


class TestClassifyResult:

    def test_expected_result_favourite_wins(self):
        """Strong team winning should be expected_result."""
        clf = classify_result("Strong","Weak", 2,0, elo_state=ELO)
        assert clf["classification"] == "expected_result"

    def test_real_upset_xg_supports_underdog(self):
        """Underdog wins AND had better xG → real upset."""
        clf = classify_result(
            "Weak","Strong", 1,0,
            home_xg=1.5, away_xg=0.4,
            elo_state=ELO,
        )
        assert clf["classification"] == "real_upset"
        assert clf["upset_type"] == "B_real"
        assert clf["update_strength"] == "amplified"

    def test_lucky_upset_xg_favours_loser(self):
        """Underdog wins but favourite dominated xG → lucky upset."""
        clf = classify_result(
            "Weak","Strong", 1,0,
            home_xg=0.3, away_xg=2.5,   # Strong dominated xG but lost
            elo_state=ELO,
        )
        assert clf["classification"] == "lucky_upset"
        assert clf["upset_type"] == "A_lucky"
        assert clf["update_strength"] == "normal"

    def test_draw_is_expected_result(self):
        """Draws between near-equal teams are expected."""
        clf = classify_result("Equal_A","Equal_B", 1,1, elo_state=ELO)
        assert clf["classification"] == "expected_result"

    def test_wc2022_saudi_vs_argentina(self):
        """Saudi Arabia beating Argentina (2022) was xG-lucky upset."""
        clf = classify_result(
            "Saudi Arabia","Argentina", 2,1,
            home_xg=0.6, away_xg=2.8,
            elo_state=ELO,
        )
        assert clf["classification"] == "lucky_upset"

    def test_winner_field_correct(self):
        """Winner field should match actual result."""
        clf = classify_result("Brazil","Cameroon", 0,1, elo_state=ELO)
        assert clf["winner"] == "Cameroon"

    def test_draw_winner_field(self):
        """Draw should set winner to 'draw'."""
        clf = classify_result("France","England", 1,1, elo_state=ELO)
        assert clf["winner"] == "draw"

    def test_surprise_level_major(self):
        """Strong vs Weak upset should have major surprise level."""
        clf = classify_result("Weak","Strong", 1,0,
                             home_xg=0.3, away_xg=2.5, elo_state=ELO)
        assert clf["surprise_level"] == "major"

    def test_surprise_level_none_for_expected(self):
        """Expected result should have none surprise level."""
        clf = classify_result("Strong","Weak", 3,0, elo_state=ELO)
        assert clf["surprise_level"] == "none"

    def test_no_xg_falls_back_to_elo(self):
        """Without xG, major ELO surprise should be treated as real upset."""
        clf = classify_result("Weak","Strong", 2,0,
                             home_xg=None, away_xg=None, elo_state=ELO)
        assert clf["classification"] in ("real_upset", "lucky_upset")
        assert clf["xg_supported"] is None

    def test_elo_surprise_value_in_range(self):
        """ELO surprise should always be between 0 and 1."""
        clf = classify_result("Spain","Morocco", 0,0, elo_state=ELO)
        assert 0 <= clf["elo_surprise"] <= 1.0


class TestClassifyMatchday:

    def test_returns_list(self):
        results = [
            {"home_team":"Brazil","away_team":"France","home_score":2,"away_score":1},
            {"home_team":"England","away_team":"Panama","home_score":3,"away_score":0},
        ]
        clfs = classify_matchday(results, elo_state=ELO)
        assert isinstance(clfs, list)
        assert len(clfs) == 2

    def test_skips_incomplete_results(self):
        results = [
            {"home_team":"Brazil","away_team":"France"},  # no scores
            {"home_team":"Spain","away_team":"Germany","home_score":1,"away_score":0},
        ]
        clfs = classify_matchday(results, elo_state=ELO)
        assert len(clfs) == 1   # incomplete one skipped

    def test_empty_results(self):
        clfs = classify_matchday([], elo_state=ELO)
        assert clfs == []


class TestSummariseTournamentUpsets:

    def test_summary_structure(self):
        results = [
            {"home_team":"Strong","away_team":"Weak","home_score":2,"away_score":0},
            {"home_team":"Weak","away_team":"Strong","home_score":1,"away_score":0,
             "home_xg":0.3,"away_xg":2.5},
        ]
        clfs = classify_matchday(results, elo_state=ELO)
        summary = summarise_tournament_upsets(clfs)

        assert "total_matches" in summary
        assert "lucky_upsets" in summary
        assert "real_upsets" in summary
        assert "upset_rate" in summary
        assert summary["total_matches"] == 2

    def test_upset_rate_in_range(self):
        results = [
            {"home_team":"Brazil","away_team":"France","home_score":1,"away_score":0},
        ]
        clfs = classify_matchday(results, elo_state=ELO)
        summary = summarise_tournament_upsets(clfs)
        assert 0 <= summary["upset_rate"] <= 1.0

    def test_no_results(self):
        summary = summarise_tournament_upsets([])
        assert summary["total_matches"] == 0
        assert summary["upset_rate"] == 0
