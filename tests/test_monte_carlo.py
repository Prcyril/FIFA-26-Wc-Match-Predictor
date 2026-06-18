"""
tests/test_monte_carlo.py
─────────────────────────
Unit tests for bracket logic and Monte Carlo simulation outputs.

Run with: pytest tests/test_monte_carlo.py -v
"""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


class TestBracketLogic:

    def test_group_draw_loads(self):
        from src.simulation.bracket import load_group_draw
        groups = load_group_draw()
        assert len(groups) == 12           # 12 groups
        for label, teams in groups.items():
            assert len(teams) == 4          # 4 teams per group

    def test_group_draw_no_duplicate_teams(self):
        from src.simulation.bracket import load_group_draw
        groups = load_group_draw()
        all_teams = [t for ts in groups.values() for t in ts]
        assert len(all_teams) == len(set(all_teams)), "Duplicate teams in group draw"

    def test_group_draw_has_48_teams(self):
        from src.simulation.bracket import load_group_draw
        groups = load_group_draw()
        all_teams = [t for ts in groups.values() for t in ts]
        assert len(all_teams) == 48

    def test_get_qualifiers_top_2_per_group(self):
        from src.simulation.bracket import get_qualifiers_from_groups

        # Simulate group results
        group_results = {
            "A": [
                {"team":"TeamA1","points":9,"gd":5,"goals_for":7,"position":1},
                {"team":"TeamA2","points":6,"gd":2,"goals_for":4,"position":2},
                {"team":"TeamA3","points":3,"gd":-2,"goals_for":2,"position":3},
                {"team":"TeamA4","points":0,"gd":-5,"goals_for":1,"position":4},
            ],
        }
        qualified, thirds = get_qualifiers_from_groups(group_results)
        assert "A1" in qualified
        assert qualified["A1"] == "TeamA1"
        assert "A2" in qualified
        assert qualified["A2"] == "TeamA2"
        assert len(thirds) == 1   # one 3rd place team

    def test_build_r32_fixtures(self):
        from src.simulation.bracket import build_r32_fixtures

        # Minimal qualified dict
        qualified = {
            "A1":"BrazilTest","B2":"FranceTest",
            "C1":"SpainTest","D2":"GermanyTest",
            "E1":"EnglandTest","F2":"ArgentinaTest",
            "G1":"PortugalTest","H2":"NetherlandsTest",
            "I1":"CroatiaTest","J2":"SenegalTest",
            "K1":"MoroccoTest","L2":"JapanTest",
            "A2":"MexicoTest","B1":"USATest",
            "C2":"ColombiaTest","D1":"UruguayTest",
            "E2":"BelgiumTest","F1":"DenmarkTest",
            "G2":"SwitzerlandTest","H1":"PolandTest",
            "I2":"SouthKoreaTest","J1":"IranTest",
            "K2":"SerbiaTest","L1":"EcuadorTest",
            "3rd_1":"PanamaTest","3rd_2":"BoliviaTest",
            "3rd_3":"VenezuelaTest","3rd_4":"SenegalTest",
            "3rd_5":"GhanaTest","3rd_6":"TunisiaTest",
            "3rd_7":"CostaRicaTest","3rd_8":"UzbekistanTest",
        }
        fixtures = build_r32_fixtures(qualified)
        assert len(fixtures) == 16   # 16 R32 matches

    def test_pair_for_next_round(self):
        from src.simulation.bracket import pair_for_next_round
        winners = ["A","B","C","D","E","F","G","H"]
        pairs = pair_for_next_round(winners)
        assert len(pairs) == 4
        assert pairs[0] == ("A","B")
        assert pairs[3] == ("G","H")

    def test_simulate_knockout_round_returns_winners(self):
        from src.simulation.bracket import simulate_knockout_round
        rng = np.random.default_rng(42)

        # Simple predict_fn: always 50/50
        def predict_fn(features): return (0.45, 0.10, 0.45)
        def shootout_fn(a, b, f): return 0.5

        fixtures = [("Brazil","France"), ("Spain","Germany"), ("England","Argentina")]
        winners = simulate_knockout_round(
            fixtures, predict_fn, shootout_fn, rng, "qf"
        )
        assert len(winners) == 3
        for w in winners:
            assert w in {"Brazil","France","Spain","Germany","England","Argentina"}

    def test_simulate_group_stage_returns_4_per_group(self):
        from src.simulation.bracket import simulate_group_stage, load_group_draw
        rng = np.random.default_rng(42)

        def predict_fn(features): return (0.40, 0.25, 0.35)

        groups = {"A": ["Brazil","France","Argentina","England"]}
        results = simulate_group_stage(groups, predict_fn, rng)

        assert "A" in results
        assert len(results["A"]) == 4
        for team_data in results["A"]:
            assert "team" in team_data
            assert "points" in team_data
            assert team_data["played"] == 3   # each team plays 3 group games


class TestShootoutModel:

    def test_returns_probabilities_summing_to_one(self):
        from src.models.shootout import predict_shootout_winner
        features = {
            "shootout_win_rate_a": 0.6,
            "shootout_win_rate_b": 0.4,
            "shootout_experience_a": 10,
            "shootout_experience_b": 8,
        }
        pred = predict_shootout_winner("TeamA","TeamB", features)
        total = pred["shootout_win_prob_a"] + pred["shootout_win_prob_b"]
        assert abs(total - 1.0) < 0.001

    def test_better_record_gives_higher_prob(self):
        from src.models.shootout import predict_shootout_winner
        features_good = {
            "shootout_win_rate_a": 0.75,
            "shootout_win_rate_b": 0.40,
            "shootout_experience_a": 10,
            "shootout_experience_b": 10,
        }
        pred = predict_shootout_winner("Good","Poor", features_good)
        assert pred["shootout_win_prob_a"] > 0.5

    def test_no_data_gives_fifty_fifty(self):
        from src.models.shootout import predict_shootout_winner
        features = {
            "shootout_win_rate_a": 0.5,
            "shootout_win_rate_b": 0.5,
            "shootout_experience_a": 0,
            "shootout_experience_b": 0,
        }
        pred = predict_shootout_winner("NewTeam","AnotherNew", features)
        assert abs(pred["shootout_win_prob_a"] - 0.5) < 0.01

    def test_method_field_present(self):
        from src.models.shootout import predict_shootout_winner
        features = {
            "shootout_win_rate_a": 0.6,
            "shootout_win_rate_b": 0.4,
            "shootout_experience_a": 5,
            "shootout_experience_b": 5,
        }
        pred = predict_shootout_winner("A","B", features)
        assert pred["method"] in ("historical","blended","prior")

    def test_sample_returns_one_team(self):
        from src.models.shootout import sample_shootout_winner
        features = {
            "shootout_win_rate_a": 0.6,
            "shootout_win_rate_b": 0.4,
            "shootout_experience_a": 8,
            "shootout_experience_b": 8,
        }
        rng = np.random.default_rng(42)
        winner = sample_shootout_winner("TeamA","TeamB", features, rng)
        assert winner in ("TeamA","TeamB")


class TestSimulationOutputs:

    def test_simulation_results_structure(self):
        """Simulation results must contain required keys."""
        from src.simulation.monte_carlo import load_simulation_results
        results = load_simulation_results()
        if results is None:
            pytest.skip("No simulation results — run monte_carlo.py first")

        assert "win_probs" in results
        assert "round_probs" in results
        assert "top_finals" in results
        assert "n_simulations" in results

    def test_win_probs_sum_to_one(self):
        from src.simulation.monte_carlo import load_simulation_results
        results = load_simulation_results()
        if results is None:
            pytest.skip("No simulation results")

        total = sum(results["win_probs"].values())
        assert abs(total - 1.0) < 0.05, f"Win probs sum to {total}, expected ~1.0"

    def test_round_probs_monotonically_decreasing(self):
        """P(reach final) <= P(reach SF) <= P(reach QF) etc."""
        from src.simulation.monte_carlo import load_simulation_results
        results = load_simulation_results()
        if results is None:
            pytest.skip("No simulation results")

        rounds = ["r32","r16","qf","sf","final","winner"]
        for team, probs in list(results["round_probs"].items())[:5]:
            vals = [probs.get(r, 0) for r in rounds]
            for i in range(len(vals)-1):
                assert vals[i] >= vals[i+1] - 0.02, (
                    f"{team}: {rounds[i]}={vals[i]:.3f} < {rounds[i+1]}={vals[i+1]:.3f}"
                )

    def test_confidence_decay_schedule(self):
        from src.updater.confidence_decay import apply_confidence_decay
        base = 0.70
        # More elapsed matches and more upsets → lower confidence
        c0 = apply_confidence_decay(base, 0, 0)
        c1 = apply_confidence_decay(base, 10, 0)
        c2 = apply_confidence_decay(base, 10, 5)
        assert c0 > c1 > c2
        assert all(0 <= c <= 1 for c in [c0, c1, c2])
