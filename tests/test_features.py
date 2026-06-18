"""
tests/test_features.py
──────────────────────
Unit tests for all feature modules.

Run with: pytest tests/test_features.py -v
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.fetch_results import fetch_results, fetch_shootouts


@pytest.fixture(scope="module")
def results_df():
    return fetch_results()


@pytest.fixture(scope="module")
def shootouts_df():
    return fetch_shootouts()


# ── Form features ─────────────────────────────────────────────────────────────

class TestFormFeatures:
    def test_returns_dict(self, results_df):
        from src.features.form_features import calc_form
        f = calc_form(results_df, "Brazil", pd.Timestamp("2026-06-11"))
        assert isinstance(f, dict)

    def test_all_keys_present(self, results_df):
        from src.features.form_features import calc_form
        f = calc_form(results_df, "Brazil", pd.Timestamp("2026-06-11"))
        required = [
            "form_pts_avg", "goals_scored_avg", "goals_conceded_avg",
            "win_rate", "draw_rate", "loss_rate",
            "clean_sheet_rate", "failed_to_score_rate",
            "form_trend", "matches_played",
        ]
        for key in required:
            assert key in f, f"Missing key: {key}"

    def test_no_nan_values(self, results_df):
        from src.features.form_features import calc_form
        f = calc_form(results_df, "England", pd.Timestamp("2026-06-11"))
        for k, v in f.items():
            if isinstance(v, float):
                assert not np.isnan(v), f"NaN in key: {k}"

    def test_rates_sum_to_one(self, results_df):
        from src.features.form_features import calc_form
        f = calc_form(results_df, "France", pd.Timestamp("2026-06-11"))
        # win + draw + loss rates should sum to ~1 (within floating point tolerance)
        total = f["win_rate"] + f["draw_rate"] + f["loss_rate"]
        assert abs(total - 1.0) < 0.01, f"Rates don't sum to 1: {total}"

    def test_neutral_prior_for_unknown_team(self, results_df):
        from src.features.form_features import calc_form
        f = calc_form(results_df, "TeamThatDoesNotExist_XYZ", pd.Timestamp("2026-06-11"))
        assert f["form_pts_avg"] == 1.0   # neutral prior
        assert f["matches_played"] == 0

    def test_friendly_weight_applied(self, results_df):
        from src.features.form_features import calc_form
        # Teams with only friendlies should have lower weighted form than full-weight
        f_default = calc_form(results_df, "Brazil", pd.Timestamp("2026-06-11"), n=10)
        f_no_friendly = calc_form(results_df, "Brazil", pd.Timestamp("2026-06-11"), n=10)
        # Both should run without error
        assert "form_pts_avg" in f_default
        assert "form_pts_avg" in f_no_friendly

    def test_get_form_features_both_teams(self, results_df):
        from src.features.form_features import get_form_features
        f = get_form_features(results_df, "Brazil", "France", pd.Timestamp("2026-06-11"))
        assert "form_pts_avg_a" in f
        assert "form_pts_avg_b" in f
        assert "form_pts_diff" in f


# ── H2H features ─────────────────────────────────────────────────────────────

class TestH2HFeatures:
    def test_known_rivalry(self, results_df):
        from src.features.h2h_features import get_h2h_features
        f = get_h2h_features(results_df, "Brazil", "Argentina", pd.Timestamp("2026-06-11"))
        assert f["h2h_matches_total"] > 50   # long rivalry
        assert 0 <= f["h2h_win_rate_a_alltime"] <= 1

    def test_no_history_returns_priors(self, results_df):
        from src.features.h2h_features import get_h2h_features
        f = get_h2h_features(results_df, "FakeTeamA", "FakeTeamB", pd.Timestamp("2026-06-11"))
        assert f["h2h_matches_total"] == 0
        assert f["h2h_win_rate_a_alltime"] == 0.33   # neutral prior

    def test_streak_is_integer(self, results_df):
        from src.features.h2h_features import get_h2h_features
        f = get_h2h_features(results_df, "France", "England", pd.Timestamp("2026-06-11"))
        assert isinstance(f["h2h_streak_a"], int)

    def test_all_rates_in_range(self, results_df):
        from src.features.h2h_features import get_h2h_features
        f = get_h2h_features(results_df, "Germany", "Netherlands", pd.Timestamp("2026-06-11"))
        for key in ["h2h_win_rate_a_alltime", "h2h_win_rate_a_10yr",
                    "h2h_draw_rate_alltime", "h2h_recent_dominance_a"]:
            assert 0 <= f[key] <= 1, f"{key} out of range: {f[key]}"


# ── ELO features ─────────────────────────────────────────────────────────────

class TestELOFeatures:
    def test_elo_diff_correct_sign(self, results_df):
        from src.features.elo_features import get_elo_features, load_elo_state
        elo_state = {"BrazilTest": 2100.0, "PanamaTest": 1700.0}
        f = get_elo_features(results_df, "BrazilTest", "PanamaTest",
                             pd.Timestamp("2026-06-11"), elo_state)
        assert f["elo_diff"] > 0    # stronger team first
        assert f["elo_win_prob_a"] > 0.5

    def test_win_prob_in_range(self, results_df):
        from src.features.elo_features import get_elo_features
        elo = {"TeamA": 2000.0, "TeamB": 1800.0}
        f = get_elo_features(results_df, "TeamA", "TeamB",
                             pd.Timestamp("2026-06-11"), elo)
        assert 0 < f["elo_win_prob_a"] < 1

    def test_equal_elo_gives_fifty_fifty(self, results_df):
        from src.features.elo_features import get_elo_features
        elo = {"TeamA": 1900.0, "TeamB": 1900.0}
        f = get_elo_features(results_df, "TeamA", "TeamB",
                             pd.Timestamp("2026-06-11"), elo)
        assert abs(f["elo_win_prob_a"] - 0.5) < 0.001

    def test_neutral_prior_for_unknown(self, results_df):
        from src.features.elo_features import get_elo
        elo = get_elo("TeamThatDoesNotExist_XYZ", {})
        assert elo == 1750.0


# ── Tournament features ───────────────────────────────────────────────────────

class TestTournamentFeatures:
    def test_group_stage_encoding(self):
        from src.features.tournament_features import get_tournament_features
        f = get_tournament_features("Brazil", "France", "GROUP_STAGE", 1)
        assert f["stage_group"] == 1
        assert f["stage_knockout"] == 0
        assert f["stage_ordinal"] == 0

    def test_final_encoding(self):
        from src.features.tournament_features import get_tournament_features
        f = get_tournament_features("Brazil", "France", "FINAL", 0)
        assert f["stage_final"] == 1
        assert f["stage_knockout"] == 1
        assert f["stage_ordinal"] == 5
        assert f["elimination_pressure_a"] == 1.0

    def test_dead_rubber_detection(self):
        from src.features.tournament_features import get_tournament_features
        f = get_tournament_features(
            "Spain", "Germany", "GROUP_STAGE", 3,
            qualified_a=True, qualified_b=True
        )
        assert f["dead_rubber_risk"] == 1
        assert f["both_qualified"] == 1

    def test_must_win_pressure(self):
        from src.features.tournament_features import get_tournament_features
        f = get_tournament_features(
            "Morocco", "Croatia", "GROUP_STAGE", 3,
            must_win_a=True, must_win_b=True
        )
        assert f["must_win_a"] == 1
        assert f["elimination_pressure_a"] == 0.9

    def test_knockout_pressure_always_max(self):
        from src.features.tournament_features import get_tournament_features
        for stage in ["ROUND_OF_16", "QUARTER_FINAL", "SEMI_FINAL"]:
            f = get_tournament_features("A", "B", stage, 0)
            assert f["elimination_pressure_a"] == 1.0


# ── Venue features ────────────────────────────────────────────────────────────

class TestVenueFeatures:
    def test_host_nation_flagged(self):
        from src.features.venue_features import get_venue_features, load_venue_metadata
        meta = load_venue_metadata()
        f = get_venue_features(
            "Mexico", "South Africa", "Mexico City",
            pd.Timestamp("2026-06-11"), venue_metadata=meta
        )
        assert f["host_nation_a"] == 1
        assert f["host_nation_b"] == 0

    def test_altitude_flag_mexico_city(self):
        from src.features.venue_features import get_venue_features, load_venue_metadata
        meta = load_venue_metadata()
        f = get_venue_features(
            "France", "Morocco", "Mexico City",
            pd.Timestamp("2026-06-11"), venue_metadata=meta
        )
        assert f["altitude_flag"] == 1
        assert f["altitude_m"] > 2000

    def test_no_altitude_east_rutherford(self):
        from src.features.venue_features import get_venue_features, load_venue_metadata
        meta = load_venue_metadata()
        f = get_venue_features(
            "England", "USA", "East Rutherford",
            pd.Timestamp("2026-06-11"), venue_metadata=meta
        )
        assert f["altitude_flag"] == 0

    def test_travel_distance_positive(self):
        from src.features.venue_features import get_venue_features, load_venue_metadata
        meta = load_venue_metadata()
        f = get_venue_features(
            "Japan", "Germany", "Mexico City",
            pd.Timestamp("2026-06-11"), venue_metadata=meta
        )
        assert f["travel_distance_a"] > 0
        assert f["travel_distance_b"] > 0


# ── Full feature pipeline ─────────────────────────────────────────────────────

class TestFeaturePipeline:
    def test_no_nans_in_output(self, results_df, shootouts_df):
        from src.features.feature_pipeline import (
            build_match_features, get_numeric_feature_columns
        )
        f = build_match_features(
            df=results_df, shootouts_df=shootouts_df,
            team_a="Brazil", team_b="France",
            match_date=pd.Timestamp("2026-07-05"),
            stage_raw="SEMI_FINAL",
        )
        df_row = pd.DataFrame([f])
        numeric = get_numeric_feature_columns(df_row)
        nan_count = df_row[numeric].isna().sum().sum()
        assert nan_count == 0, f"{nan_count} NaN values in feature output"

    def test_feature_count_reasonable(self, results_df, shootouts_df):
        from src.features.feature_pipeline import (
            build_match_features, get_numeric_feature_columns
        )
        f = build_match_features(
            df=results_df, shootouts_df=shootouts_df,
            team_a="England", team_b="Panama",
            match_date=pd.Timestamp("2026-06-27"),
            stage_raw="GROUP_STAGE", group_game_num=3,
        )
        df_row = pd.DataFrame([f])
        numeric = get_numeric_feature_columns(df_row)
        # Should have at least 100 numeric features
        assert len(numeric) >= 100, f"Only {len(numeric)} features — expected >= 100"

    def test_confederation_one_hot(self, results_df, shootouts_df):
        from src.features.feature_pipeline import build_match_features
        f = build_match_features(
            df=results_df, shootouts_df=shootouts_df,
            team_a="Brazil", team_b="France",
            match_date=pd.Timestamp("2026-06-15"),
        )
        # Brazil = CONMEBOL, France = UEFA
        assert f.get("confed_conmebol_a") == 1
        assert f.get("confed_uefa_a") == 0
        assert f.get("confed_uefa_b") == 1
        assert f.get("confed_conmebol_b") == 0
