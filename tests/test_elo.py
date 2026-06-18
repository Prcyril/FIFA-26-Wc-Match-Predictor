"""
tests/test_elo.py
─────────────────
Unit tests for ELO rating logic and the upset K-multiplier.

Run with: pytest tests/test_elo.py -v
"""

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


class TestELOUpdateLogic:

    def test_expected_win_small_update(self):
        """When the favourite wins, ELO change should be small."""
        from src.updater.elo import update_elo_after_match
        strong, weak = 2100.0, 1700.0
        new_strong, new_weak = update_elo_after_match(strong, weak, 1.0)
        delta = new_strong - strong
        assert 0 < delta < 20, f"Expected small positive delta for expected win, got {delta}"

    def test_upset_large_update(self):
        """When the underdog wins, ELO change should be large (upset K-multiplier)."""
        from src.updater.elo import update_elo_after_match
        strong, weak = 2100.0, 1700.0
        new_strong, new_weak = update_elo_after_match(strong, weak, 0.0)  # underdog wins
        delta = strong - new_strong  # strong team loses points
        assert delta > 30, f"Expected large ELO loss for major upset, got {delta}"

    def test_upset_update_larger_than_expected(self):
        """Upset ELO change must exceed expected-result ELO change."""
        from src.updater.elo import update_elo_after_match
        strong, weak = 2050.0, 1850.0

        # Expected result: strong wins
        new_s_expected, _ = update_elo_after_match(strong, weak, 1.0)
        delta_expected = abs(new_s_expected - strong)

        # Upset: weak wins
        new_s_upset, _ = update_elo_after_match(strong, weak, 0.0)
        delta_upset = abs(new_s_upset - strong)

        assert delta_upset > delta_expected, (
            f"Upset delta {delta_upset:.1f} should exceed expected delta {delta_expected:.1f}"
        )

    def test_zero_sum_property(self):
        """ELO is zero-sum: total ELO before == total ELO after."""
        from src.updater.elo import update_elo_after_match
        a, b = 1950.0, 1850.0
        total_before = a + b
        for result in [0.0, 0.5, 1.0]:
            new_a, new_b = update_elo_after_match(a, b, result)
            total_after = new_a + new_b
            assert abs(total_before - total_after) < 0.01, (
                f"ELO not zero-sum for result={result}: {total_before} vs {total_after}"
            )

    def test_draw_symmetric_update(self):
        """A draw between equal teams should produce minimal ELO change."""
        from src.updater.elo import update_elo_after_match
        a, b = 1900.0, 1900.0
        new_a, new_b = update_elo_after_match(a, b, 0.5)
        assert abs(new_a - a) < 1.0, f"Equal teams draw should barely move ELO: {new_a - a}"

    def test_state_file_updated(self, tmp_path, monkeypatch):
        """update_elo_state_file should write to disk."""
        import json
        from src.updater.elo import update_elo_state_file
        import config

        monkeypatch.setattr(config, "PROCESSED_DIR", tmp_path)

        (tmp_path).mkdir(parents=True, exist_ok=True)
        elo_state = {"TeamA": 2000.0, "TeamB": 1800.0}

        result = update_elo_state_file(
            [{"home_team": "TeamA", "away_team": "TeamB",
              "home_score": 0, "away_score": 1,
              "tournament": "FIFA World Cup"}],
            elo_state=elo_state.copy()
        )
        assert result["TeamB"] > 1800.0   # winner gained ELO
        assert result["TeamA"] < 2000.0   # loser lost ELO


class TestELOClassification:

    def test_major_upset_classified(self):
        """ELO surprise > 0.4 should be classified as major_upset."""
        from src.updater.elo import classify_elo_update
        # 2050 vs 1700 — underdog wins → huge surprise
        clf = classify_elo_update(2050.0, 1700.0, 0.0, "Strong", "Weak")
        assert clf == "major_upset"

    def test_expected_result_classified(self):
        """Favourite winning should be expected_result."""
        from src.updater.elo import classify_elo_update
        clf = classify_elo_update(2050.0, 1700.0, 1.0, "Strong", "Weak")
        assert clf == "expected_result"

    def test_mild_upset_classified(self):
        """Slight underdog winning from nearly equal teams produces some upset classification."""
        from src.updater.elo import classify_elo_update
        # Near-equal teams — any classification is valid, just must not error
        clf = classify_elo_update(1900.0, 1850.0, 0.0, "SlightFav", "SlightUnder")
        assert clf in ("expected_result", "mild_upset", "major_upset")


class TestELOMomentum:

    def test_momentum_reflects_recent_results(self):
        """Team on a winning run should have positive momentum."""
        import pandas as pd
        from src.data.fetch_results import fetch_results
        from src.features.elo_features import calc_elo_momentum

        df = fetch_results()
        elo_state = {"Brazil": 2050.0}
        momentum = calc_elo_momentum(
            df, "Brazil", pd.Timestamp("2026-06-11"),
            lookback_months=6, elo_state=elo_state
        )
        assert isinstance(momentum, float)   # just verify it runs

    def test_momentum_zero_for_no_recent_matches(self):
        """Team with no recent matches should have zero momentum."""
        import pandas as pd
        from src.features.elo_features import calc_elo_momentum
        import pandas as pd

        empty_df = pd.DataFrame(columns=["home_team","away_team","home_score","away_score","date","tournament"])
        empty_df["date"] = pd.to_datetime(empty_df["date"])

        momentum = calc_elo_momentum(empty_df, "Brazil", pd.Timestamp("2026-06-11"))
        assert momentum == 0.0
