"""
pipeline/daily_run.py
──────────────────────
Main daily orchestrator — runs all 9 steps from PLAN.md §9.

Designed to run once per day (suggested: 06:00 local time).

Steps:
  1  Pull overnight match results
  2  Classify each result → expected / real upset / lucky upset
  3  Update ELO ratings for all teams that played
  4  Bayesian update of team belief distributions
  5  Refit calibration layer on all WC results so far
  6  Re-run Monte Carlo simulation (10,000 iterations)
  7  Generate updated predictions for today's matches
  8  Flag any predictions that shifted > 10% vs yesterday
  9  Output → updated match predictions + tournament odds + model health

Usage:
    python -m pipeline.daily_run              # full daily run
    python -m pipeline.daily_run --dry-run    # test without writing to disk
    python -m pipeline.daily_run --skip-sim   # skip Monte Carlo (faster)
    python -m pipeline.daily_run --n-sims 500 # fewer simulations (faster)
"""

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SEP = "─" * 60


def step(n: int, title: str) -> None:
    logger.info(f"\n{SEP}")
    logger.info(f"  Step {n}: {title}")
    logger.info(SEP)


def run_daily_pipeline(
    dry_run: bool = False,
    skip_sim: bool = False,
    n_sims: int = None,
    matchday_label: str = "",
) -> dict:
    """
    Execute the full daily pipeline.

    Parameters
    ----------
    dry_run       : if True, run everything but don't write state files
    skip_sim      : skip Monte Carlo simulation (much faster)
    n_sims        : override simulation count
    matchday_label: e.g. "Group Stage MD3"

    Returns
    -------
    dict with summary of what ran and any errors
    """
    run_log = {
        "date":         date.today().isoformat(),
        "started_at":   datetime.now(timezone.utc).isoformat(),
        "dry_run":      dry_run,
        "steps":        {},
        "errors":       [],
    }

    start_total = time.time()

    # ── Pre-load shared data (once, passed to all steps) ─────────────────────
    logger.info("Pre-loading shared data ...")
    from src.data.fetch_results  import fetch_results, fetch_shootouts
    from src.features.elo_features    import load_elo_state
    from src.features.squad_features  import load_squad_data
    from src.features.venue_features  import load_venue_metadata

    df          = fetch_results()
    shootouts   = fetch_shootouts()
    elo_state   = load_elo_state()
    squad_data  = load_squad_data()
    venue_meta  = load_venue_metadata()

    yesterdays_results         = []
    yesterdays_classifications = []
    todays_fixtures            = []
    todays_predictions         = []

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 1: Pull overnight match results
    # ──────────────────────────────────────────────────────────────────────────
    step(1, "Pull overnight match results")
    t0 = time.time()
    try:
        from src.data.fetch_fixtures import (
            fetch_fixtures, parse_fixtures,
            get_finished_matches, get_todays_fixtures, update_live_results,
        )
        from src.data.fetch_xg import fetch_yesterdays_xg

        fixtures_raw = fetch_fixtures(force=True)  # always refresh during tournament
        if fixtures_raw:
            all_fixtures        = parse_fixtures(fixtures_raw)
            yesterdays_results  = get_finished_matches(fixtures_raw)
            todays_fixtures     = get_todays_fixtures(fixtures_raw)

            if not dry_run:
                update_live_results(fixtures_raw)

            logger.info(f"  Yesterday's results: {len(yesterdays_results)}")
            logger.info(f"  Today's fixtures:    {len(todays_fixtures)}")
        else:
            logger.warning("  No fixture data from football-data.org — using cache")

        # Pull xG for yesterday's matches (for upset classification)
        xg_data = {}
        if yesterdays_results and config.USE_XG_FEATURES:
            xg_list = fetch_yesterdays_xg(yesterdays_results)
            xg_data = {str(x["fixture_id"]): x for x in xg_list if "fixture_id" in x}
            logger.info(f"  xG data fetched: {len(xg_data)} matches")

        run_log["steps"]["1_pull_results"] = {
            "status": "ok",
            "n_results": len(yesterdays_results),
            "n_today": len(todays_fixtures),
            "elapsed": round(time.time() - t0, 1),
        }
    except Exception as e:
        logger.error(f"  Step 1 failed: {e}")
        run_log["errors"].append(f"Step 1: {e}")
        xg_data = {}

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 2: Classify each result
    # ──────────────────────────────────────────────────────────────────────────
    step(2, "Classify results → expected / real upset / lucky upset")
    t0 = time.time()
    try:
        from src.simulation.upset_classifier import classify_matchday

        if yesterdays_results:
            # Load odds cache for classification
            odds_cache_path = Path(config.CACHE_DIR) / "odds_cache.json"
            odds_cache = (json.loads(odds_cache_path.read_text()) if odds_cache_path.exists() and odds_cache_path.stat().st_size > 0 else {})

            yesterdays_classifications = classify_matchday(
                yesterdays_results, xg_data, odds_cache, elo_state
            )
            n_upsets = sum(1 for c in yesterdays_classifications if c["classification"] != "expected_result")
            n_real   = sum(1 for c in yesterdays_classifications if c["classification"] == "real_upset")
            logger.info(f"  {len(yesterdays_classifications)} classified, {n_upsets} upsets ({n_real} real)")
        else:
            logger.info("  No results to classify")

        run_log["steps"]["2_classify"] = {
            "status": "ok",
            "n_classified": len(yesterdays_classifications),
            "elapsed": round(time.time() - t0, 1),
        }
    except Exception as e:
        logger.error(f"  Step 2 failed: {e}")
        run_log["errors"].append(f"Step 2: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 3: Update ELO ratings
    # ──────────────────────────────────────────────────────────────────────────
    step(3, "Update ELO ratings")
    t0 = time.time()
    try:
        from src.updater.elo import update_elo_state_file

        if yesterdays_results and not dry_run:
            elo_state = update_elo_state_file(yesterdays_results, elo_state)
            logger.info(f"  ELO updated for {len(yesterdays_results)} matches")
        elif dry_run:
            logger.info("  [DRY RUN] ELO update skipped")

        run_log["steps"]["3_elo"] = {"status": "ok", "elapsed": round(time.time() - t0, 1)}
    except Exception as e:
        logger.error(f"  Step 3 failed: {e}")
        run_log["errors"].append(f"Step 3: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 4: Bayesian update team beliefs
    # ──────────────────────────────────────────────────────────────────────────
    step(4, "Bayesian update team belief distributions")
    t0 = time.time()
    try:
        from src.updater.bayesian_updater import update_beliefs_after_matches, load_team_beliefs

        beliefs = load_team_beliefs()
        if yesterdays_results and not dry_run:
            beliefs = update_beliefs_after_matches(
                yesterdays_results, beliefs, xg_data
            )
            logger.info(f"  Beliefs updated for {len(yesterdays_results)} matches")
        elif dry_run:
            logger.info("  [DRY RUN] Belief update skipped")

        run_log["steps"]["4_beliefs"] = {"status": "ok", "elapsed": round(time.time() - t0, 1)}
    except Exception as e:
        logger.error(f"  Step 4 failed: {e}")
        run_log["errors"].append(f"Step 4: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 5: Update group standings + refit calibration layer
    # ──────────────────────────────────────────────────────────────────────────
    step(5, "Update group standings + refit calibration layer")
    t0 = time.time()
    try:
        from src.updater.group_tracker   import update_group_standings
        from src.updater.recalibrator    import refit_calibration_layer, load_live_results

        if yesterdays_results and not dry_run:
            update_group_standings(yesterdays_results)
            logger.info("  Group standings updated")

            live_results = load_live_results()
            if len(live_results) >= 3:
                refit_calibration_layer(live_results, df, shootouts)
                logger.info(f"  Calibration refitted on {len(live_results)} WC results")
            else:
                logger.info(f"  Calibration unchanged ({len(live_results)} results — need ≥3)")
        elif dry_run:
            logger.info("  [DRY RUN] Standings and calibration update skipped")

        run_log["steps"]["5_calibration"] = {"status": "ok", "elapsed": round(time.time() - t0, 1)}
    except Exception as e:
        logger.error(f"  Step 5 failed: {e}")
        run_log["errors"].append(f"Step 5: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 6: Re-run Monte Carlo simulation
    # ──────────────────────────────────────────────────────────────────────────
    step(6, "Re-run Monte Carlo simulation")
    t0 = time.time()
    if skip_sim:
        logger.info("  Skipped (--skip-sim flag)")
        run_log["steps"]["6_simulation"] = {"status": "skipped"}
    else:
        try:
            from src.simulation.monte_carlo        import run_simulations
            from src.reporting.tournament_odds     import archive_current_results

            if not dry_run:
                archive_current_results()

            sim_n = n_sims or config.N_SIMULATIONS
            logger.info(f"  Running {sim_n:,} simulations ...")

            sim_results = run_simulations(
                n_simulations=sim_n,
                df=df,
                shootouts_df=shootouts,
                elo_state=elo_state,
                squad_data=squad_data,
                venue_meta=venue_meta,
            )

            if sim_results:
                top_team = max(sim_results["win_probs"], key=sim_results["win_probs"].get)
                top_prob = sim_results["win_probs"][top_team]
                logger.info(f"  Simulation complete. Favourite: {top_team} ({top_prob:.1%})")

            run_log["steps"]["6_simulation"] = {
                "status":  "ok",
                "n_sims":  sim_n,
                "elapsed": round(time.time() - t0, 1),
            }
        except Exception as e:
            logger.error(f"  Step 6 failed: {e}")
            run_log["errors"].append(f"Step 6: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 7: Generate today's predictions
    # ──────────────────────────────────────────────────────────────────────────
    step(7, "Generate updated predictions for today's matches")
    t0 = time.time()
    try:
        from src.features.feature_pipeline import build_match_features
        from src.models.predict            import predict_match
        from src.updater.group_tracker     import load_group_standings, get_team_status

        group_standings = load_group_standings()

        for fixture in todays_fixtures:
            team_a  = fixture.get("home_team", "")
            team_b  = fixture.get("away_team", "")
            date_str = fixture.get("date", "")
            stage   = fixture.get("stage", "GROUP_STAGE")
            city    = fixture.get("venue_city", "")

            if not team_a or not team_b:
                continue

            try:
                status_a = get_team_status(team_a, group_standings)
                status_b = get_team_status(team_b, group_standings)

                features = build_match_features(
                    df=df,
                    shootouts_df=shootouts,
                    team_a=team_a,
                    team_b=team_b,
                    match_date=date_str,
                    stage_raw=stage,
                    venue_city=city,
                    qualified_a=status_a.get("qualified", False),
                    qualified_b=status_b.get("qualified", False),
                    must_win_a=status_a.get("must_win", False),
                    must_win_b=status_b.get("must_win", False),
                    group_standings=group_standings,
                    elo_state=elo_state,
                    squad_data=squad_data,
                    venue_metadata=venue_meta,
                )

                is_knockout = features.get("stage_knockout", 0)
                stage_type  = "knockout" if is_knockout else "group_stage"
                pred = predict_match(features, stage_type)
                todays_predictions.append(pred)

            except Exception as e:
                logger.warning(f"  Prediction failed for {team_a} vs {team_b}: {e}")

        logger.info(f"  Generated {len(todays_predictions)} predictions")
        run_log["steps"]["7_predict"] = {
            "status":  "ok",
            "n_predictions": len(todays_predictions),
            "elapsed": round(time.time() - t0, 1),
        }
    except Exception as e:
        logger.error(f"  Step 7 failed: {e}")
        run_log["errors"].append(f"Step 7: {e}")

    # ──────────────────────────────────────────────────────────────────────────
    # STEP 8 + 9: Generate daily report (includes shift detection)
    # ──────────────────────────────────────────────────────────────────────────
    step(8, "Generate daily report (shift detection + output)")
    t0 = time.time()
    try:
        from src.reporting.daily_report import generate_daily_report, print_daily_report

        report = generate_daily_report(
            todays_predictions=todays_predictions,
            yesterdays_results=yesterdays_results,
            yesterdays_classifications=yesterdays_classifications,
            matchday_label=matchday_label,
        )

        print_daily_report(report)

        run_log["steps"]["8_report"] = {
            "status":  "ok",
            "n_shifted": len(report.get("shifted_predictions", [])),
            "elapsed": round(time.time() - t0, 1),
        }
    except Exception as e:
        logger.error(f"  Step 8 failed: {e}")
        run_log["errors"].append(f"Step 8: {e}")

    # ── Run log ───────────────────────────────────────────────────────────────
    total_elapsed = round(time.time() - start_total, 1)
    run_log["completed_at"]  = datetime.now(timezone.utc).isoformat()
    run_log["total_elapsed"] = total_elapsed
    run_log["success"]       = len(run_log["errors"]) == 0

    logger.info(f"\n{'═'*60}")
    if run_log["success"]:
        logger.info(f"  ✓ Daily pipeline complete in {total_elapsed}s")
    else:
        logger.info(f"  ⚠ Pipeline complete with {len(run_log['errors'])} error(s) in {total_elapsed}s")
        for err in run_log["errors"]:
            logger.info(f"    • {err}")
    logger.info(f"{'═'*60}\n")

    return run_log


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="WC 2026 daily prediction pipeline")
    parser.add_argument("--dry-run",    action="store_true", help="Run without writing state files")
    parser.add_argument("--skip-sim",   action="store_true", help="Skip Monte Carlo simulation")
    parser.add_argument("--n-sims",     type=int, default=None, help="Override simulation count")
    parser.add_argument("--matchday",   default="", help="Matchday label (e.g. 'Group Stage MD1')")
    args = parser.parse_args()

    log = run_daily_pipeline(
        dry_run=args.dry_run,
        skip_sim=args.skip_sim,
        n_sims=args.n_sims,
        matchday_label=args.matchday,
    )

    sys.exit(0 if log.get("success") else 1)
