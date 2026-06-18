"""
ensemble.py
───────────
Stacking ensemble: trains a meta-learner on the out-of-fold
predictions of the three base models.

Architecture:
  Level 0 (base models): RandomForest, XGBoost, LogisticRegression
  Level 1 (meta-learner): LogisticRegression on stacked OOF probabilities

The meta-learner sees:
  - P(home_win), P(draw), P(away_win) from each of 3 base models = 9 inputs
  - Trained on out-of-fold predictions to avoid overfitting

Saved to:
  models/group_stage/meta_learner.pkl
  models/knockout/meta_learner.pkl

Usage:
    python -m src.models.ensemble    # trains meta-learner using saved base models
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.models.train import (
    build_training_data, get_X_y, load_models, save_models, load_feature_columns,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def build_oof_predictions(
    base_models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = 5,
) -> np.ndarray:
    """
    Build out-of-fold predictions for meta-learner training.

    For each fold:
      - Train base models on in-fold data
      - Predict probabilities on out-of-fold data

    Returns (n_samples, n_models * 3) array of OOF probabilities.
    """
    n_samples   = len(X)
    n_models    = len(base_models)
    oof_preds   = np.zeros((n_samples, n_models * 3))

    kf = StratifiedKFold(n_splits=n_splits, shuffle=False)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y)):
        logger.info(f"  OOF fold {fold + 1}/{n_splits} ...")
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr        = y.iloc[train_idx]

        for i, (name, model) in enumerate(base_models.items()):
            import copy
            model_copy = copy.deepcopy(model)
            model_copy.fit(X_tr, y_tr)
            proba = model_copy.predict_proba(X_val)   # (n_val, 3)
            oof_preds[val_idx, i*3:(i+1)*3] = proba

    return oof_preds


def train_meta_learner(oof_preds: np.ndarray, y: pd.Series) -> Pipeline:
    """
    Train the meta-learner (stacking Level 1) on OOF predictions.

    Logistic Regression on stacked base model probabilities.
    Standard scaling applied to handle different probability scales.
    """
    meta = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=1.0,
            max_iter=1000,

            random_state=42,
        )),
    ])
    meta.fit(oof_preds, y)
    return meta


def stack_predictions(
    base_models: dict,
    X: pd.DataFrame,
) -> np.ndarray:
    """
    Generate stacked input for the meta-learner from base model predictions.

    Returns (n_samples, n_models * 3) probability array.
    """
    proba_list = []
    for model in base_models.values():
        proba_list.append(model.predict_proba(X))
    return np.hstack(proba_list)


def predict_ensemble(
    base_models: dict,
    meta_learner,
    X: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run full ensemble prediction.

    Returns
    -------
    y_pred      : (n_samples,) class predictions
    y_proba     : (n_samples, 3) probability array [home_win, draw, away_win]
    """
    stacked = stack_predictions(base_models, X)
    y_proba = meta_learner.predict_proba(stacked)
    y_pred  = np.argmax(y_proba, axis=1)
    return y_pred, y_proba


def load_meta_learner(stage_type: str):
    """Load saved meta-learner for a stage type."""
    path = Path(config.MODELS_DIR) / stage_type / "meta_learner.pkl"
    if not path.exists():
        raise FileNotFoundError(f"Meta-learner not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data.fetch_results import fetch_results, fetch_shootouts

    logger.info("Loading data ...")
    df        = fetch_results()
    shootouts = fetch_shootouts()

    for stage_type in ["group_stage", "knockout"]:
        logger.info(f"\n{'─'*50}")
        logger.info(f"Building meta-learner: {stage_type}")
        logger.info(f"{'─'*50}")

        # Load base models
        base_models = load_models(stage_type)
        if not base_models:
            logger.warning(f"No base models found for {stage_type} — run train.py first")
            continue

        # Build training data
        train_df = build_training_data(
            df, shootouts,
            train_start_year=2006,
            train_end_year=2021,
            include_qualifiers=True,
        )
        if train_df.empty:
            logger.warning("No training data — skipping")
            continue

        try:
            feat_cols = load_feature_columns()
            X, y = get_X_y(train_df)
            # Align columns
            missing = set(feat_cols) - set(X.columns)
            extra   = set(X.columns) - set(feat_cols)
            if missing:
                for col in missing:
                    X[col] = 0
            X = X[feat_cols]
        except FileNotFoundError:
            logger.warning("feature_columns.json not found — using all numeric cols")
            X, y = get_X_y(train_df)

        logger.info(f"Building OOF predictions ({len(X):,} matches) ...")
        oof_preds = build_oof_predictions(base_models, X, y, n_splits=5)

        logger.info("Training meta-learner ...")
        meta = train_meta_learner(oof_preds, y)

        # Save
        out_path = Path(config.MODELS_DIR) / stage_type / "meta_learner.pkl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "wb") as f:
            pickle.dump(meta, f)
        logger.info(f"Meta-learner saved → {out_path}")

    logger.info("\n✓ Ensemble training complete")
    logger.info("  Next step: python -m src.models.calibrate")
