"""
calibrate.py
────────────
Probability calibration layer using Platt scaling (CalibratedClassifierCV).

Why calibration matters:
  A model that predicts "70% home win" should be right ~70% of the time.
  Raw RandomForest and XGBoost probabilities are often poorly calibrated.
  Platt scaling corrects the probability mapping without changing predictions.

Two calibrators trained:
  - group_stage/calibrator.pkl  — fitted on group stage training data
  - knockout/calibrator.pkl     — fitted on knockout training data

During the tournament, the calibrator is REFITTED daily on in-tournament
results (see updater/recalibrator.py) while base models stay frozen.

Usage:
    python -m src.models.calibrate    # calibrate after training ensemble
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.models.train    import (
    build_training_data, get_X_y, load_models, load_feature_columns,
)
from src.models.ensemble import stack_predictions, load_meta_learner

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def train_calibrator(
    base_models: dict,
    meta_learner,
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "sigmoid",
) -> Pipeline:
    """
    Fit a calibration layer on the ensemble predictions.

    Instead of calibrating each base model, we calibrate the final
    meta-learner output. This is the only layer refitted during the
    tournament (base models and meta-learner stay frozen).

    Parameters
    ----------
    base_models   : fitted base models dict
    meta_learner  : fitted meta-learner pipeline
    X             : feature matrix
    y             : outcome labels
    method        : 'sigmoid' (Platt) or 'isotonic'

    Returns
    -------
    Fitted calibration pipeline
    """
    # Get ensemble probability predictions
    stacked = stack_predictions(base_models, X)
    proba   = meta_learner.predict_proba(stacked)   # (n_samples, 3)

    # Calibrate per class (one-vs-rest for multiclass)
    # We fit a sigmoid/logistic on the raw probabilities → calibrated probs
    calibrators = {}
    for cls_idx in range(3):   # 0=home_win, 1=draw, 2=away_win
        proba_cls = proba[:, cls_idx]
        y_bin     = (y == cls_idx).astype(int)

        if method == "sigmoid":
            cal = Pipeline([
                ("scaler", StandardScaler()),
                ("platt", LogisticRegression(C=1.0, max_iter=500, random_state=42)),
            ])
        else:
            from sklearn.isotonic import IsotonicRegression
            cal = IsotonicRegression(out_of_bounds="clip")

        cal.fit(proba_cls.reshape(-1, 1), y_bin)
        calibrators[cls_idx] = cal

    return calibrators


def apply_calibration(calibrators: dict, proba: np.ndarray) -> np.ndarray:
    """
    Apply calibration to raw ensemble probabilities.

    Parameters
    ----------
    calibrators : dict of class_idx → fitted calibrator
    proba       : (n_samples, 3) raw probabilities

    Returns
    -------
    (n_samples, 3) calibrated probabilities, renormalised to sum to 1
    """
    cal_proba = np.zeros_like(proba)
    for cls_idx, cal in calibrators.items():
        raw_cls = proba[:, cls_idx].reshape(-1, 1)
        if hasattr(cal, "predict_proba"):
            cal_proba[:, cls_idx] = cal.predict_proba(raw_cls)[:, 1]
        else:
            cal_proba[:, cls_idx] = cal.predict(raw_cls.ravel())

    # Renormalise rows to sum to 1
    row_sums = cal_proba.sum(axis=1, keepdims=True)
    row_sums = np.where(row_sums == 0, 1, row_sums)
    return cal_proba / row_sums


def save_calibrator(calibrators: dict, stage_type: str) -> None:
    """Save calibration dict to models/{stage_type}/calibrator.pkl"""
    path = Path(config.MODELS_DIR) / stage_type / "calibrator.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(calibrators, f)
    logger.info(f"Calibrator saved → {path}")


def load_calibrator(stage_type: str) -> dict:
    """Load fitted calibrators for a stage type."""
    path = Path(config.MODELS_DIR) / stage_type / "calibrator.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Calibrator not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def compute_calibration_metrics(
    y_true: pd.Series,
    proba: np.ndarray,
) -> dict:
    """
    Compute calibration quality metrics.

    Returns dict with log_loss, brier_score per class, and ECE.
    """
    from sklearn.metrics import log_loss, brier_score_loss

    ll      = log_loss(y_true, proba, labels=[0, 1, 2])
    brier_0 = brier_score_loss((y_true == 0).astype(int), proba[:, 0])
    brier_1 = brier_score_loss((y_true == 1).astype(int), proba[:, 1])
    brier_2 = brier_score_loss((y_true == 2).astype(int), proba[:, 2])

    # Expected Calibration Error (ECE) for home win
    fraction_pos, mean_pred_pos = calibration_curve(
        (y_true == 0).astype(int), proba[:, 0], n_bins=10
    )
    ece = np.mean(np.abs(fraction_pos - mean_pred_pos))

    return {
        "log_loss":       round(ll, 4),
        "brier_home_win": round(brier_0, 4),
        "brier_draw":     round(brier_1, 4),
        "brier_away_win": round(brier_2, 4),
        "ece_home_win":   round(ece, 4),
    }


def get_confidence_tier(prob_max: float, prob_entropy: float) -> str:
    """
    Assign HIGH/MED/LOW/TOSS confidence tier to a prediction.

    Parameters
    ----------
    prob_max     : probability of the most likely outcome
    prob_entropy : entropy of the probability distribution

    Returns
    -------
    'HIGH' | 'MED' | 'LOW' | 'TOSS'
    """
    if prob_max >= 0.65:
        return "HIGH"
    elif prob_max >= 0.50:
        return "MED"
    elif prob_max >= 0.40:
        return "LOW"
    else:
        return "TOSS"


def get_prediction_confidence_interval(
    base_models: dict,
    X_single: pd.DataFrame,
    n_bootstrap: int = 200,
) -> dict:
    """
    Compute bootstrap confidence interval for a single match prediction.

    Resamples the base model predictions to estimate uncertainty.
    Returns mean probability + 95% CI per outcome.
    """
    proba_samples = []
    n = len(X_single)

    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        sample_probas = []
        for model in base_models.values():
            p = model.predict_proba(X_single.iloc[idx])
            sample_probas.append(p.mean(axis=0))
        proba_samples.append(np.mean(sample_probas, axis=0))

    proba_arr   = np.array(proba_samples)
    mean_proba  = proba_arr.mean(axis=0)
    ci_lower    = np.percentile(proba_arr, 2.5, axis=0)
    ci_upper    = np.percentile(proba_arr, 97.5, axis=0)

    return {
        "prob_home_win": round(float(mean_proba[0]), 4),
        "prob_draw":     round(float(mean_proba[1]), 4),
        "prob_away_win": round(float(mean_proba[2]), 4),
        "ci_lower_home": round(float(ci_lower[0]), 4),
        "ci_upper_home": round(float(ci_upper[0]), 4),
        "ci_width_home": round(float(ci_upper[0] - ci_lower[0]), 4),
    }


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data.fetch_results import fetch_results, fetch_shootouts

    logger.info("Loading data ...")
    df        = fetch_results()
    shootouts = fetch_shootouts()

    for stage_type in ["group_stage", "knockout"]:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Calibrating: {stage_type}")
        logger.info(f"{'─'*50}")

        base_models = load_models(stage_type)
        if not base_models:
            logger.warning(f"No base models for {stage_type} — run train.py first")
            continue

        try:
            meta = load_meta_learner(stage_type)
        except FileNotFoundError:
            logger.warning(f"No meta-learner for {stage_type} — run ensemble.py first")
            continue

        train_df = build_training_data(
            df, shootouts,
            train_start_year=2006,
            train_end_year=2021,
            include_qualifiers=True,
        )

        if train_df.empty:
            continue

        try:
            feat_cols = load_feature_columns()
            X, y = get_X_y(train_df)
            missing = set(feat_cols) - set(X.columns)
            for col in missing:
                X[col] = 0
            X = X[feat_cols]
        except FileNotFoundError:
            X, y = get_X_y(train_df)

        logger.info("Training calibrators ...")
        calibrators = train_calibrator(base_models, meta, X, y, method="sigmoid")
        save_calibrator(calibrators, stage_type)

        # Evaluate calibration quality
        stacked = stack_predictions(base_models, X)
        raw_proba = meta.predict_proba(stacked)
        cal_proba = apply_calibration(calibrators, raw_proba)

        raw_metrics = compute_calibration_metrics(y, raw_proba)
        cal_metrics = compute_calibration_metrics(y, cal_proba)

        logger.info(f"\n  Calibration improvement ({stage_type}):")
        logger.info(f"  {'Metric':<20} {'Before':>10} {'After':>10}")
        logger.info(f"  {'─'*42}")
        for key in raw_metrics:
            logger.info(
                f"  {key:<20} {raw_metrics[key]:>10.4f} {cal_metrics[key]:>10.4f}"
            )

    logger.info("\n✓ Calibration complete")
    logger.info("  Next step: python -m src.models.predict (test predictions)")
