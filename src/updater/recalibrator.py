"""
updater/recalibrator.py
────────────────────────
Daily calibration layer refit on accumulated WC 2026 results.

Key principle (PLAN.md §5.3):
  ONLY the calibration layer is refitted — base models and meta-learner stay frozen.
  Retraining the full ensemble on 8-24 matches would overfit catastrophically.
  Adjusting the probability mapping is safe.

Weight schedule:
  < 8 matches:  trust pre-tournament model (weight = 0.1)
  8-24 matches: blend old and new         (weight = 0.3)
  24+ matches:  trust in-tournament data  (weight = 0.6)

State: models/{stage_type}/calibrator.pkl is overwritten after each matchday.
Daily snapshots saved to models/snapshots/ for rollback.
"""

import logging
import pickle
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.models.train     import load_models, load_feature_columns, get_X_y, OUTCOME_LABELS
from src.models.ensemble  import stack_predictions, load_meta_learner
from src.models.calibrate import (
    save_calibrator, load_calibrator, apply_calibration,
    train_calibrator, compute_calibration_metrics,
)
from src.features.feature_pipeline import build_match_features

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def _get_recalibration_weight(n_matches_played: int) -> float:
    """Return weight for in-tournament data vs pre-tournament calibration."""
    if n_matches_played < 8:
        return config.RECAL_WEIGHT_EARLY
    elif n_matches_played < 24:
        return config.RECAL_WEIGHT_MID
    else:
        return config.RECAL_WEIGHT_LATE


def snapshot_calibrator(stage_type: str) -> None:
    """Save a timestamped snapshot of the current calibrator before overwriting."""
    src = Path(config.MODELS_DIR) / stage_type / "calibrator.pkl"
    if not src.exists():
        return
    ts  = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    dst = Path(config.MODELS_DIR) / "snapshots" / f"calibrator_{stage_type}_{ts}.pkl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    logger.debug(f"Calibrator snapshot → {dst}")


def refit_calibration_layer(
    live_results: list[dict],
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    stage_type: str = "group_stage",
    elo_state: dict | None = None,
    squad_data: dict | None = None,
    venue_meta: dict | None = None,
) -> dict | None:
    """
    Refit the calibration layer on accumulated in-tournament results.

    Parameters
    ----------
    live_results  : list of completed WC 2026 match dicts
    df            : full historical results dataframe (for feature building)
    shootouts_df  : shootout records
    stage_type    : 'group_stage' or 'knockout'
    elo_state, squad_data, venue_meta : pre-loaded data (loaded if None)

    Returns
    -------
    Updated calibrators dict, or None if insufficient data.
    """
    if not live_results:
        logger.info("No live results — calibration unchanged")
        return None

    n_matches = len(live_results)
    refit_weight = _get_recalibration_weight(n_matches)
    logger.info(
        f"Recalibrating {stage_type} ({n_matches} in-tournament matches, "
        f"weight={refit_weight:.1f}) ..."
    )

    # Load base models and meta-learner
    try:
        base_models = load_models(stage_type)
        meta        = load_meta_learner(stage_type)
        feat_cols   = load_feature_columns()
    except FileNotFoundError as e:
        logger.error(f"Cannot recalibrate: {e}")
        return None

    # Build feature matrix for live results
    from src.features.venue_features  import load_venue_metadata
    from src.features.elo_features    import load_elo_state
    from src.features.squad_features  import load_squad_data

    if elo_state is None:
        elo_state = load_elo_state()
    if squad_data is None:
        squad_data = load_squad_data()
    if venue_meta is None:
        venue_meta = load_venue_metadata()

    rows = []
    for match in live_results:
        team_a  = match.get("home_team", "")
        team_b  = match.get("away_team", "")
        date    = match.get("date", "")
        hs      = match.get("home_score")
        as_     = match.get("away_score")
        stage   = match.get("stage", "GROUP_STAGE")

        if not team_a or not team_b or hs is None or as_ is None:
            continue

        try:
            features = build_match_features(
                df=df,
                shootouts_df=shootouts_df,
                team_a=team_a,
                team_b=team_b,
                match_date=pd.Timestamp(date),
                stage_raw=stage,
                elo_state=elo_state,
                squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            # Encode outcome
            if hs > as_:
                features["outcome"] = 0
            elif hs == as_:
                features["outcome"] = 1
            else:
                features["outcome"] = 2
            rows.append(features)
        except Exception as e:
            logger.debug(f"Feature build failed for {team_a} vs {team_b}: {e}")

    if len(rows) < 3:
        logger.warning(f"Only {len(rows)} usable matches — need ≥3 for recalibration")
        return None

    live_df = pd.DataFrame(rows)

    # Align feature columns
    for col in feat_cols:
        if col not in live_df.columns:
            live_df[col] = 0
    X_live = live_df[feat_cols].astype(float)
    y_live = live_df["outcome"].astype(int)

    # Get predictions for live matches
    stacked       = stack_predictions(base_models, X_live)
    live_proba    = meta.predict_proba(stacked)

    # Load current (pre-tournament) calibrators as baseline
    snapshot_calibrator(stage_type)  # save before overwriting
    try:
        old_calibrators = load_calibrator(stage_type)
        old_cal_proba   = apply_calibration(old_calibrators, live_proba)
    except FileNotFoundError:
        old_calibrators = None
        old_cal_proba   = live_proba

    # Fit new calibrators on live results
    new_calibrators = train_calibrator(base_models, meta, X_live, y_live, method="sigmoid")

    # Blend: weighted average of old and new calibration
    # This prevents overcorrection from a small sample
    if old_calibrators is not None and refit_weight < 1.0:
        blended_calibrators = _blend_calibrators(
            old_calibrators, new_calibrators, refit_weight
        )
    else:
        blended_calibrators = new_calibrators

    # Save updated calibrators
    save_calibrator(blended_calibrators, stage_type)

    # Log improvement
    new_cal_proba = apply_calibration(blended_calibrators, live_proba)
    old_metrics   = compute_calibration_metrics(y_live, old_cal_proba)
    new_metrics   = compute_calibration_metrics(y_live, new_cal_proba)

    logger.info(f"  Calibration update ({stage_type}):")
    logger.info(f"  Log-loss: {old_metrics['log_loss']:.4f} → {new_metrics['log_loss']:.4f}")
    logger.info(f"  Brier:    {old_metrics['brier_home_win']:.4f} → {new_metrics['brier_home_win']:.4f}")

    return blended_calibrators


def _blend_calibrators(
    old_cals: dict,
    new_cals: dict,
    new_weight: float,
) -> dict:
    """
    Blend old and new calibrators by blending their underlying parameters.

    For Logistic Regression (Platt scaling): blend coefficients directly.
    """
    blended = {}
    old_w = 1.0 - new_weight

    for cls_idx in range(3):
        old_cal = old_cals.get(cls_idx)
        new_cal = new_cals.get(cls_idx)

        if old_cal is None or new_cal is None:
            blended[cls_idx] = new_cal or old_cal
            continue

        # Both are sklearn Pipelines with a LogisticRegression step
        try:
            old_lr = old_cal.named_steps["platt"]
            new_lr = new_cal.named_steps["platt"]

            blended_lr = LogisticRegression(C=1.0, max_iter=500, random_state=42)
            blended_lr.coef_      = old_w * old_lr.coef_      + new_weight * new_lr.coef_
            blended_lr.intercept_ = old_w * old_lr.intercept_ + new_weight * new_lr.intercept_
            blended_lr.classes_   = old_lr.classes_

            blended_pipe = Pipeline([
                ("scaler", old_cal.named_steps["scaler"]),
                ("platt",  blended_lr),
            ])
            blended[cls_idx] = blended_pipe
        except (AttributeError, KeyError):
            # Fall back to new calibrator if blending fails
            blended[cls_idx] = new_cal

    return blended


def load_live_results() -> list[dict]:
    """Load accumulated WC 2026 live results from CSV."""
    path = Path(config.PROCESSED_DIR) / "wc_2026_results_live.csv"
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict("records")
    except Exception as e:
        logger.warning(f"Could not load live results: {e}")
        return []


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data.fetch_results import fetch_results, fetch_shootouts

    df        = fetch_results()
    shootouts = fetch_shootouts()
    results   = load_live_results()

    print(f"\nRecalibration check: {len(results)} in-tournament results available\n")

    if len(results) < 3:
        print("  Not enough live results for recalibration (need ≥3)")
        print("  This runs automatically during daily_run.py")
    else:
        for stage_type in ["group_stage", "knockout"]:
            refit_calibration_layer(results, df, shootouts, stage_type)
        print("\n✓ Recalibration complete")
