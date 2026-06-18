"""
pipeline/backfill.py
─────────────────────
Backfill historical WC predictions for validation.

Uses walk-forward evaluation: for each historical WC match, builds
features using only data available before that match, generates a
prediction, and compares to the actual result.

This gives honest out-of-sample performance estimates for:
  - WC 2022 (primary holdout — same squads as WC 2026)
  - WC 2018 (secondary holdout)
  - UEFA qualifiers 2023–2025 (most relevant for WC 2026 squads)

From PLAN.md §12 (Temporal Validation Strategy).

Usage:
    python -m pipeline.backfill --year 2022         # WC 2022 only
    python -m pipeline.backfill --year 2022 2018    # both WC years
    python -m pipeline.backfill --qualifiers        # 2023-2025 qualifiers
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

BACKFILL_RESULTS_PATH = Path(config.PROCESSED_DIR) / "backfill_results.json"


def run_backfill(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    target_year: int,
    target_tournament: str = "FIFA World Cup",
    n_matches: int | None = None,
) -> dict:
    """
    Walk-forward backfill for a specific year and tournament.

    For each match in the target year/tournament:
      - Build features using only historical data before that match date
      - Generate a prediction using the pre-trained model
      - Record prediction vs actual outcome

    Parameters
    ----------
    df                  : full historical results dataframe
    shootouts_df        : shootout records
    target_year         : year to evaluate (e.g. 2022)
    target_tournament   : tournament name to filter
    n_matches           : limit to first N matches (for quick testing)

    Returns
    -------
    dict with predictions, actuals, and performance metrics
    """
    from src.features.feature_pipeline import build_match_features
    from src.features.elo_features      import load_elo_state
    from src.features.squad_features    import load_squad_data
    from src.features.venue_features    import load_venue_metadata
    from src.models.train               import load_models, load_feature_columns, OUTCOME_MAP
    from src.models.ensemble            import stack_predictions, load_meta_learner
    from src.models.calibrate           import apply_calibration, load_calibrator, get_confidence_tier

    # Filter target matches
    target_matches = df[
        (df["tournament"] == target_tournament) &
        (df["date"].dt.year == target_year) &
        (df["home_score"].notna()) &
        (df["away_score"].notna())
    ].sort_values("date").reset_index(drop=True)

    if n_matches:
        target_matches = target_matches.head(n_matches)

    logger.info(
        f"Backfilling {len(target_matches)} {target_tournament} {target_year} matches ..."
    )

    elo_state  = load_elo_state()
    squad_data = load_squad_data()
    venue_meta = load_venue_metadata()
    feat_cols  = load_feature_columns()

    # Pre-load models once — group_stage model used for all historical WC matches
    # (same convention as build_training_data which always passes stage="GROUP_STAGE"
    # for FIFA World Cup rows, regardless of actual knockout stage)
    stage_type   = "group_stage"
    base_models  = load_models(stage_type)
    meta_learner = load_meta_learner(stage_type)
    calibrators  = load_calibrator(stage_type)

    # ── Phase 1: Build features for every match ───────────────────────────────
    feature_rows = []   # list of feature dicts
    meta_rows    = []   # parallel list of match metadata + actual outcome

    for _, row in target_matches.iterrows():
        team_a = row["home_team"]
        team_b = row["away_team"]
        date   = row["date"]
        hs     = int(row["home_score"])
        as_    = int(row["away_score"])

        # Encode actual outcome — must match OUTCOME_MAP: 0=home_win, 1=draw, 2=away_win
        if hs > as_:
            actual = OUTCOME_MAP["home_win"]
        elif hs == as_:
            actual = OUTCOME_MAP["draw"]
        else:
            actual = OUTCOME_MAP["away_win"]

        try:
            features = build_match_features(
                df=df,
                shootouts_df=shootouts_df,
                team_a=team_a,
                team_b=team_b,
                match_date=date,
                stage_raw="GROUP_STAGE",
                elo_state=elo_state,
                squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            feature_rows.append(features)
            meta_rows.append({
                "team_a":            team_a,
                "team_b":            team_b,
                "match_date":        date.strftime("%Y-%m-%d"),
                "tournament":        target_tournament,
                "actual_outcome":    actual,
                "actual_home_score": hs,
                "actual_away_score": as_,
            })
        except Exception as e:
            logger.debug(f"  Skipped {team_a} vs {team_b}: {e}")

    if not feature_rows:
        logger.warning("No features could be built — check data and model state")
        return {}

    # ── Phase 2: Bulk prediction (same pipeline as known-good computation) ────
    X = pd.DataFrame(feature_rows)
    for col in feat_cols:
        if col not in X.columns:
            X[col] = 0.0
    X = X[feat_cols].astype(float)

    stacked   = stack_predictions(base_models, X)
    raw_proba = meta_learner.predict_proba(stacked)          # (n, 3)
    cal_proba = apply_calibration(calibrators, raw_proba)    # (n, 3)
    y_pred    = np.argmax(cal_proba, axis=1).tolist()

    # ── Phase 3: Assemble per-match results ───────────────────────────────────
    results = []
    for i, meta in enumerate(meta_rows):
        probs  = cal_proba[i]
        actual = meta["actual_outcome"]

        prob_home = float(probs[0])
        prob_draw = float(probs[1])
        prob_away = float(probs[2])
        prob_max  = max(prob_home, prob_draw, prob_away)
        entropy   = float(-np.sum(probs * np.log(probs + 1e-10)))

        result = {
            **meta,
            "prob_home_win":   round(prob_home, 4),
            "prob_draw":       round(prob_draw, 4),
            "prob_away_win":   round(prob_away, 4),
            "predicted_outcome": ["home_win", "draw", "away_win"][y_pred[i]],
            "confidence_tier": get_confidence_tier(prob_max, entropy),
            "match_log_loss":  round(-np.log(max(float(probs[actual]), 1e-10)), 4),
        }
        results.append(result)

    # Compute aggregate metrics
    if not results:
        logger.warning("No backfill results generated")
        return {}

    y_true  = [r["actual_outcome"] for r in results]
    y_proba = [
        [r["prob_home_win"], r["prob_draw"], r["prob_away_win"]]
        for r in results
    ]
    y_pred_list = [int(np.argmax(p)) for p in y_proba]

    from src.reporting.performance_tracker import compute_log_loss, compute_brier_score, compute_accuracy
    ll    = compute_log_loss(y_true, y_proba)
    brier = compute_brier_score(y_true, y_proba)
    acc   = compute_accuracy(y_true, y_pred_list)

    # Confidence tier distribution
    tier_counts = {}
    for r in results:
        t = r.get("confidence_tier", "UNK")
        tier_counts[t] = tier_counts.get(t, 0) + 1

    # Accuracy by tier
    tier_acc = {}
    for tier in ["HIGH", "MED", "LOW", "TOSS"]:
        tier_preds = [(t, p) for r, (t, p) in zip(results, zip(y_true, y_pred_list))
                      if r.get("confidence_tier") == tier]
        if tier_preds:
            tier_acc[tier] = round(sum(t == p for t, p in tier_preds) / len(tier_preds), 3)

    backfill_result = {
        "year":         target_year,
        "tournament":   target_tournament,
        "n_matches":    len(results),
        "accuracy":     acc,
        "log_loss":     ll,
        "brier_score":  brier,
        "tier_counts":  tier_counts,
        "tier_accuracy": tier_acc,
        "match_results": results,
    }

    logger.info(
        f"\nBackfill results — {target_tournament} {target_year}:\n"
        f"  Matches:    {len(results)}\n"
        f"  Accuracy:   {acc:.3f}\n"
        f"  Log-loss:   {ll:.3f}\n"
        f"  Brier:      {brier:.3f}\n"
        f"  Tier dist:  {tier_counts}\n"
        f"  Tier acc:   {tier_acc}"
    )

    return backfill_result


def save_backfill_results(all_results: list[dict]) -> None:
    BACKFILL_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Don't save full match_results (too large) — just summary metrics
    summary = []
    for r in all_results:
        s = {k: v for k, v in r.items() if k != "match_results"}
        summary.append(s)
    BACKFILL_RESULTS_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(f"Backfill summary saved → {BACKFILL_RESULTS_PATH}")


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill historical WC predictions")
    parser.add_argument("--year",        type=int, nargs="+", default=[2022],
                        help="WC years to evaluate (e.g. 2018 2022)")
    parser.add_argument("--qualifiers",  action="store_true",
                        help="Also evaluate on 2023-2025 qualifiers")
    parser.add_argument("--n",           type=int, default=None,
                        help="Limit to first N matches (quick test)")
    args = parser.parse_args()

    from src.data.fetch_results import fetch_results, fetch_shootouts
    df        = fetch_results()
    shootouts = fetch_shootouts()

    all_results = []

    for year in args.year:
        result = run_backfill(df, shootouts, year, "FIFA World Cup", n_matches=args.n)
        if result:
            all_results.append(result)

    if args.qualifiers:
        qualifier_tournaments = [
            "FIFA World Cup qualification",
            "UEFA Nations League",
        ]
        for tournament in qualifier_tournaments:
            for year in [2023, 2024, 2025]:
                result = run_backfill(df, shootouts, year, tournament, n_matches=args.n)
                if result and result.get("n_matches", 0) > 0:
                    all_results.append(result)

    if all_results:
        save_backfill_results(all_results)

        print(f"\n{'═'*55}")
        print(f"  Backfill Summary")
        print(f"{'═'*55}")
        print(f"  {'Tournament':<30} {'N':>4}  {'Acc':>6}  {'LL':>7}  {'Brier':>7}")
        print(f"{'─'*55}")
        for r in all_results:
            print(
                f"  {r['tournament'][:28]:<30} {r['n_matches']:>4}  "
                f"{r['accuracy']:>6.3f}  {r['log_loss']:>7.3f}  {r['brier_score']:>7.3f}"
            )
        print(f"{'═'*55}")
