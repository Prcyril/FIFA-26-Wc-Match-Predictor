"""
simulation/monte_carlo.py
──────────────────────────
Monte Carlo tournament simulator — runs 10,000 full WC simulations.

Each simulation:
  1. Simulate group stage (6 matches per group × 12 groups = 72 matches)
  2. Determine R32 qualifiers (24 group winners/runners-up + 8 best 3rds)
  3. Simulate R32 → R16 → QF → SF → Final
  4. Record which team reaches each round and wins the tournament

Output after 10,000 simulations:
  P(team wins WC)           for every team
  P(team reaches each round) for every team
  Expected number of upsets per round
  Most likely final matchup

From PLAN.md §7.
"""

import json
import logging
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.simulation.bracket import (
    load_group_draw, simulate_group_stage, get_qualifiers_from_groups,
    build_r32_fixtures, simulate_knockout_round, pair_for_next_round,
    STAGE_ORDER,
)
from src.models.shootout import predict_shootout_winner, load_shootout_model

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

ROUNDS = ["r32", "r16", "qf", "sf", "final", "winner"]


def _make_predict_fn(
    base_models: dict,
    meta_learner,
    calibrators: dict,
    feat_cols: list[str],
):
    """
    Create a prediction function closure for use in simulation.

    Returns callable: features_dict → (prob_home, prob_draw, prob_away)
    """
    from src.models.ensemble  import stack_predictions
    from src.models.calibrate import apply_calibration

    def predict_fn(features: dict) -> tuple[float, float, float]:
        X = pd.DataFrame([features])
        for col in feat_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[feat_cols].astype(float)

        stacked   = stack_predictions(base_models, X)
        raw_proba = meta_learner.predict_proba(stacked)
        cal_proba = apply_calibration(calibrators, raw_proba)[0]
        return float(cal_proba[0]), float(cal_proba[1]), float(cal_proba[2])

    return predict_fn


def _make_shootout_fn(shootout_records: dict):
    """Create a shootout probability function closure."""
    def shootout_fn(team_a: str, team_b: str, features: dict) -> float:
        rec_a = shootout_records.get(team_a, {"win_rate": 0.5, "experience": 0})
        rec_b = shootout_records.get(team_b, {"win_rate": 0.5, "experience": 0})
        feat = {
            "shootout_win_rate_a":   rec_a["win_rate"],
            "shootout_win_rate_b":   rec_b["win_rate"],
            "shootout_experience_a": rec_a["experience"],
            "shootout_experience_b": rec_b["experience"],
        }
        pred = predict_shootout_winner(team_a, team_b, feat)
        return pred["shootout_win_prob_a"]
    return shootout_fn


def run_simulations(
    n_simulations: int = None,
    df: pd.DataFrame = None,
    shootouts_df: pd.DataFrame = None,
    stage_type: str = "group_stage",
    elo_state: dict | None = None,
    squad_data: dict | None = None,
    venue_meta: dict | None = None,
    seed: int | None = None,
) -> dict:
    """
    Run N full tournament simulations.

    Parameters
    ----------
    n_simulations : number of simulations (default from config: 10_000)
    df            : historical results dataframe
    shootouts_df  : shootout records dataframe
    stage_type    : which model to use ('group_stage' or 'knockout')
    elo_state     : current ELO ratings (loads from file if None)
    squad_data    : squad data (loads from file if None)
    venue_meta    : venue metadata (loads from file if None)
    seed          : random seed for reproducibility

    Returns
    -------
    dict with simulation results:
        win_probs        : {team → P(win WC)}
        round_probs      : {team → {round → P(reach round)}}
        final_matchups   : Counter of (team_a, team_b) final pairs
        n_simulations    : actual number of simulations run
        metadata         : run info (timestamp, model version, etc.)
    """
    from src.models.train     import load_models, load_feature_columns
    from src.models.ensemble  import load_meta_learner
    from src.models.calibrate import load_calibrator
    from src.features.elo_features   import load_elo_state
    from src.features.squad_features import load_squad_data
    from src.features.venue_features import load_venue_metadata

    n_simulations = n_simulations or config.N_SIMULATIONS
    rng = np.random.default_rng(seed)

    # Load models
    logger.info("Loading models for simulation ...")
    try:
        base_models = load_models(stage_type)
        meta        = load_meta_learner(stage_type)
        calibrators = load_calibrator(stage_type)
        feat_cols   = load_feature_columns()
    except FileNotFoundError as e:
        logger.error(f"Models not found: {e}")
        logger.error("Run train.py → ensemble.py → calibrate.py first")
        return {}

    # Load data
    if elo_state is None:
        elo_state = load_elo_state()
    if squad_data is None:
        squad_data = load_squad_data()
    if venue_meta is None:
        venue_meta = load_venue_metadata()

    # Load shootout records
    shootout_records = load_shootout_model()

    # Build prediction and shootout functions
    predict_fn  = _make_predict_fn(base_models, meta, calibrators, feat_cols)
    shootout_fn = _make_shootout_fn(shootout_records)

    # Load group draw
    groups = load_group_draw()
    all_teams = [t for ts in groups.values() for t in ts]

    # Counters
    win_counts   = defaultdict(int)
    round_counts = defaultdict(lambda: defaultdict(int))
    final_pairs  = defaultdict(int)

    logger.info(f"Running {n_simulations:,} simulations ...")
    log_every = max(1, n_simulations // 10)

    # Shared feature cache: (team_a, team_b, stage) → feature dict
    # Populated on first use and reused across all simulations.
    feature_cache: dict = {}

    for sim_i in range(n_simulations):
        if (sim_i + 1) % log_every == 0:
            logger.info(f"  Simulation {sim_i + 1:,}/{n_simulations:,} ...")

        try:
            # ── Group stage ───────────────────────────────────────────────────
            group_results = simulate_group_stage(
                groups, predict_fn, rng,
                df=df, shootouts_df=shootouts_df,
                elo_state=elo_state,
                squad_data=squad_data,
                venue_meta=venue_meta,
                feature_cache=feature_cache,
            )

            qualified, _ = get_qualifiers_from_groups(group_results)

            # Record group stage survival (all 48 teams)
            for group_teams in group_results.values():
                for t in group_teams:
                    if t["position"] <= 2:
                        round_counts[t["team"]]["r32"] += 1

            # Track best 3rds
            for slot, team in qualified.items():
                if slot.startswith("3rd"):
                    round_counts[team]["r32"] += 1

            # ── R32 ───────────────────────────────────────────────────────────
            r32_fixtures = build_r32_fixtures(qualified)
            r32_winners  = simulate_knockout_round(
                r32_fixtures, predict_fn, shootout_fn, rng, "r32",
                df=df, shootouts_df=shootouts_df,
                elo_state=elo_state, squad_data=squad_data, venue_meta=venue_meta,
                feature_cache=feature_cache,
            )
            for t in r32_winners:
                round_counts[t]["r16"] += 1

            # ── R16 ───────────────────────────────────────────────────────────
            r16_fixtures = pair_for_next_round(r32_winners)
            r16_winners  = simulate_knockout_round(
                r16_fixtures, predict_fn, shootout_fn, rng, "r16",
                df=df, shootouts_df=shootouts_df,
                elo_state=elo_state, squad_data=squad_data, venue_meta=venue_meta,
                feature_cache=feature_cache,
            )
            for t in r16_winners:
                round_counts[t]["qf"] += 1

            # ── QF ────────────────────────────────────────────────────────────
            qf_fixtures = pair_for_next_round(r16_winners)
            qf_winners  = simulate_knockout_round(
                qf_fixtures, predict_fn, shootout_fn, rng, "qf",
                df=df, shootouts_df=shootouts_df,
                elo_state=elo_state, squad_data=squad_data, venue_meta=venue_meta,
                feature_cache=feature_cache,
            )
            for t in qf_winners:
                round_counts[t]["sf"] += 1

            # ── SF ────────────────────────────────────────────────────────────
            sf_fixtures = pair_for_next_round(qf_winners)
            sf_winners  = simulate_knockout_round(
                sf_fixtures, predict_fn, shootout_fn, rng, "sf",
                df=df, shootouts_df=shootouts_df,
                elo_state=elo_state, squad_data=squad_data, venue_meta=venue_meta,
                feature_cache=feature_cache,
            )
            for t in sf_winners:
                round_counts[t]["final"] += 1

            # ── Final ─────────────────────────────────────────────────────────
            if len(sf_winners) >= 2:
                finalist_a, finalist_b = sf_winners[0], sf_winners[1]
                final_pair = tuple(sorted([finalist_a, finalist_b]))
                final_pairs[final_pair] += 1

                final_result = simulate_knockout_round(
                    [(finalist_a, finalist_b)], predict_fn, shootout_fn, rng, "final",
                    df=df, shootouts_df=shootouts_df,
                    elo_state=elo_state, squad_data=squad_data, venue_meta=venue_meta,
                    feature_cache=feature_cache,
                )
                if final_result:
                    champion = final_result[0]
                    win_counts[champion] += 1
                    round_counts[champion]["winner"] += 1

        except Exception as e:
            logger.debug(f"Simulation {sim_i} failed: {e}")

    # Compute probabilities
    win_probs   = {t: win_counts[t] / n_simulations for t in all_teams}
    round_probs = {
        t: {r: round_counts[t][r] / n_simulations for r in ROUNDS}
        for t in all_teams
    }

    # Top final matchups
    top_finals = sorted(final_pairs.items(), key=lambda x: -x[1])[:10]
    top_finals_pct = [
        {"teams": list(pair), "probability": count / n_simulations}
        for pair, count in top_finals
    ]

    from datetime import datetime, timezone
    results = {
        "win_probs":      win_probs,
        "round_probs":    round_probs,
        "top_finals":     top_finals_pct,
        "n_simulations":  n_simulations,
        "metadata": {
            "run_at":         datetime.now(timezone.utc).isoformat(),
            "stage_type":     stage_type,
            "n_groups":       len(groups),
            "n_teams":        len(all_teams),
        },
    }

    # Save results
    _save_simulation_results(results)
    return results


def _save_simulation_results(results: dict) -> None:
    """Save simulation results to data/processed/simulation_results.json."""
    path = Path(config.PROCESSED_DIR) / "simulation_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # Convert defaultdict to regular dict for JSON serialisation
    serialisable = {
        "win_probs":     results["win_probs"],
        "round_probs":   {t: dict(r) for t, r in results["round_probs"].items()},
        "top_finals":    results["top_finals"],
        "n_simulations": results["n_simulations"],
        "metadata":      results["metadata"],
    }
    path.write_text(json.dumps(serialisable, indent=2, ensure_ascii=False))
    logger.info(f"Simulation results saved → {path}")


def load_simulation_results() -> dict | None:
    """Load the most recent simulation results."""
    path = Path(config.PROCESSED_DIR) / "simulation_results.json"
    if not path.exists() or path.stat().st_size == 0:
        return None
    return json.loads(path.read_text())


def format_win_prob_table(results: dict, top_n: int = 20) -> str:
    """Format tournament win probabilities as a readable table."""
    win_probs = results.get("win_probs", {})
    round_probs = results.get("round_probs", {})
    sorted_teams = sorted(win_probs.items(), key=lambda x: -x[1])[:top_n]

    lines = [
        f"\n{'─'*70}",
        f"  {'Team':<22} {'Win':>6}  {'Final':>6}  {'SF':>6}  {'QF':>6}  {'R16':>6}",
        f"{'─'*70}",
    ]
    for team, win_p in sorted_teams:
        rp = round_probs.get(team, {})
        lines.append(
            f"  {team:<22} {win_p:>6.1%}  "
            f"{rp.get('final',0):>6.1%}  "
            f"{rp.get('sf',0):>6.1%}  "
            f"{rp.get('qf',0):>6.1%}  "
            f"{rp.get('r16',0):>6.1%}"
        )
    lines.append(f"{'─'*70}")
    return "\n".join(lines)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run WC 2026 Monte Carlo simulation")
    parser.add_argument("--n",    type=int, default=1000, help="Number of simulations (default: 1000)")
    parser.add_argument("--seed", type=int, default=42,   help="Random seed")
    args = parser.parse_args()

    from src.data.fetch_results import fetch_results, fetch_shootouts

    logger.info("Loading data ...")
    df        = fetch_results()
    shootouts = fetch_shootouts()

    logger.info(f"Running {args.n} simulations ...")
    results = run_simulations(
        n_simulations=args.n,
        df=df,
        shootouts_df=shootouts,
        seed=args.seed,
    )

    if results:
        print(format_win_prob_table(results, top_n=20))

        print(f"\nTop 5 predicted finals:")
        for f in results.get("top_finals", [])[:5]:
            teams = " vs ".join(f["teams"])
            print(f"  {teams:<35} {f['probability']:.1%}")
        print()
