"""
train.py
────────
Pre-tournament model training on historical World Cup data.

Training strategy (from PLAN.md §12):
  - Training set : WC 2010, 2014, 2018 + qualifying matches 2018-2025
  - Validation   : WC 2022 holdout (never seen during training)
  - TimeSeriesSplit : enforces temporal ordering, no data leakage
  - Two separate models : group_stage and knockout

Each model trained:
  base_rf    RandomForest
  base_xgb   XGBoost
  base_lr    Logistic Regression
  → stacked via meta-learner (see ensemble.py)
  → calibrated via Platt scaling (see calibrate.py)

Saved to:
  models/group_stage/{base_rf, base_xgb, base_lr}.pkl
  models/knockout/{base_rf, base_xgb, base_lr}.pkl

Usage:
    python -m src.models.train
    python -m src.models.train --validate    # also run WC2022 holdout evaluation
    python -m src.models.train --qualifiers  # include qualifier matches in training
"""

import argparse
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.data.fetch_results      import fetch_results, fetch_shootouts, get_wc_matches
from src.features.feature_pipeline import build_match_features, get_numeric_feature_columns
from src.features.elo_features    import load_elo_state
from src.features.squad_features  import load_squad_data
from src.features.venue_features  import load_venue_metadata

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ── Match outcome encoding ────────────────────────────────────────────────────
OUTCOME_MAP = {"home_win": 0, "draw": 1, "away_win": 2}
OUTCOME_LABELS = {0: "home_win", 1: "draw", 2: "away_win"}

# ── Stage classification ──────────────────────────────────────────────────────
GROUP_STAGE_KEYWORDS = {"GROUP", "FIRST_STAGE"}

def _is_group_stage(stage: str) -> bool:
    s = (stage or "").upper().replace(" ", "_")
    return any(kw in s for kw in GROUP_STAGE_KEYWORDS)


def _get_outcome(home_score: float, away_score: float) -> int:
    if home_score > away_score:
        return OUTCOME_MAP["home_win"]
    elif home_score == away_score:
        return OUTCOME_MAP["draw"]
    else:
        return OUTCOME_MAP["away_win"]


# ── Build training dataset ────────────────────────────────────────────────────

def build_training_data(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    train_start_year: int = 2006,
    train_end_year: int = 2021,
    include_qualifiers: bool = True,
    wc_only: bool = False,
) -> pd.DataFrame:
    """
    Build feature matrix + outcome labels for training.

    Uses only WC matches and (optionally) qualifying matches.
    Respects temporal ordering — no future data leaks.

    Parameters
    ----------
    train_start_year  : earliest year to include
    train_end_year    : latest year to include (exclusive of test set)
    include_qualifiers: include WC qualifier matches (recommended — more data)
    wc_only           : use only FIFA World Cup matches

    Returns
    -------
    pd.DataFrame with features + 'outcome' column
    """
    logger.info(f"Building training data {train_start_year}–{train_end_year} ...")

    # Filter matches
    wc_tournaments = {"FIFA World Cup"}
    qualifier_tournaments = {
        "FIFA World Cup qualification",
        "UEFA Euro qualification",
        "Copa América",
        "AFC Asian Cup",
        "Africa Cup of Nations",
        "CONCACAF Gold Cup",
        "UEFA Nations League",
        "UEFA Euro",
    }

    if wc_only:
        target_tournaments = wc_tournaments
    elif include_qualifiers:
        target_tournaments = wc_tournaments | qualifier_tournaments
    else:
        target_tournaments = wc_tournaments

    mask = (
        (df["tournament"].isin(target_tournaments)) &
        (df["date"].dt.year >= train_start_year) &
        (df["date"].dt.year <= train_end_year) &
        (df["home_score"].notna()) &
        (df["away_score"].notna())
    )
    matches = df[mask].sort_values("date").reset_index(drop=True)
    logger.info(f"  Found {len(matches):,} matches for training")

    # Pre-load static data
    elo_state    = load_elo_state()
    squad_data   = load_squad_data()
    venue_meta   = load_venue_metadata()

    rows = []
    skipped = 0

    for i, row in matches.iterrows():
        team_a = row["home_team"]
        team_b = row["away_team"]
        date   = row["date"]
        stage  = "GROUP_STAGE" if row["tournament"] == "FIFA World Cup" else row["tournament"]

        try:
            features = build_match_features(
                df=df,
                shootouts_df=shootouts_df,
                team_a=team_a,
                team_b=team_b,
                match_date=date,
                stage_raw=stage,
                group_game_num=1,   # conservative default for historical data
                venue_city="",
                elo_state=elo_state,
                squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            features["outcome"]     = _get_outcome(row["home_score"], row["away_score"])
            features["match_year"]  = date.year
            features["tournament"]  = row["tournament"]
            rows.append(features)

        except Exception as e:
            logger.debug(f"Skipped match {team_a} vs {team_b} ({date.date()}): {e}")
            skipped += 1

        if (i + 1) % 200 == 0:
            logger.info(f"  Processed {i + 1}/{len(matches)} matches ...")

    if skipped:
        logger.warning(f"Skipped {skipped} matches during feature construction")

    result = pd.DataFrame(rows)
    logger.info(f"Training dataset: {len(result):,} rows × {len(result.columns)} cols")
    return result


def get_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Extract numeric feature matrix X and outcome labels y."""
    numeric_cols = get_numeric_feature_columns(df)
    X = df[numeric_cols].astype(float)
    y = df["outcome"].astype(int)
    return X, y


# ── Base model definitions ────────────────────────────────────────────────────

def get_base_models() -> dict:
    """Return dict of base model name → sklearn estimator."""
    return {
        "base_rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "base_xgb": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
        ),
        "base_lr": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                C=0.5,
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
    }


# ── Training ──────────────────────────────────────────────────────────────────

def train_models(
    train_df: pd.DataFrame,
    stage_type: str = "group",
    n_cv_splits: int = 5,
) -> dict:
    """
    Train all base models for a given stage type using TimeSeriesSplit CV.

    Parameters
    ----------
    train_df    : training dataframe with features + outcome column
    stage_type  : 'group' or 'knockout'
    n_cv_splits : number of TimeSeriesSplit folds

    Returns
    -------
    dict of model_name → fitted estimator
    """
    logger.info(f"\nTraining {stage_type} stage models ...")
    X, y = get_X_y(train_df)

    logger.info(f"  Training set: {len(X):,} rows, {len(X.columns)} features")
    logger.info(f"  Class distribution: {y.value_counts().to_dict()}")

    tscv = TimeSeriesSplit(n_splits=n_cv_splits)
    models = get_base_models()
    trained = {}

    # Balanced sample weights for XGBoost — RF and LR handle this via class_weight="balanced"
    # but XGBoost requires sample_weight passed to fit() instead
    from sklearn.utils.class_weight import compute_sample_weight
    sample_weights = compute_sample_weight("balanced", y)
    sample_weights = 1 + (sample_weights - 1) * 0.5  # softer correction — full "balanced" overcorrects draws

    for name, model in models.items():
        logger.info(f"  Training {name} ...")
        try:
            # TimeSeriesSplit cross-validation for honest evaluation
            cv_scores = cross_val_score(
                model, X, y,
                cv=tscv,
                scoring="accuracy",
                n_jobs=-1,
            )
            logger.info(
                f"    CV accuracy: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}  "
                f"(folds: {[f'{s:.3f}' for s in cv_scores]})"
            )
            # Fit on full training set — XGBoost needs explicit sample weights
            if name == "base_xgb":
                model.fit(X, y, sample_weight=sample_weights)
            else:
                model.fit(X, y)
            trained[name] = model
            logger.info(f"    ✓ {name} trained")
        except Exception as e:
            logger.error(f"    ✗ {name} failed: {e}")

    return trained


def save_models(models: dict, stage_type: str) -> None:
    """Save trained models to models/{stage_type}/ directory."""
    out_dir = Path(config.MODELS_DIR) / stage_type
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        path = out_dir / f"{name}.pkl"
        with open(path, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"  Saved → {path}")


def load_models(stage_type: str) -> dict:
    """Load trained base models for a stage type."""
    model_dir = Path(config.MODELS_DIR) / stage_type
    models = {}
    for name in ["base_rf", "base_xgb", "base_lr"]:
        path = model_dir / f"{name}.pkl"
        if path.exists():
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
        else:
            logger.warning(f"Model not found: {path}")
    return models


def save_feature_columns(feature_cols: list[str]) -> None:
    """Save the list of feature column names for consistent prediction."""
    path = Path(config.MODELS_DIR) / "feature_columns.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    path.write_text(json.dumps(feature_cols, indent=2))
    logger.info(f"Feature columns saved → {path}")


def load_feature_columns() -> list[str]:
    """Load saved feature column names."""
    import json
    path = Path(config.MODELS_DIR) / "feature_columns.json"
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError("feature_columns.json not found or empty — run training first")
    return json.loads(path.read_text())


# ── Validation on WC 2022 holdout ────────────────────────────────────────────

def evaluate_on_holdout(
    models: dict,
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    holdout_year: int = 2022,
) -> dict:
    """
    Evaluate models on WC 2022 holdout (never seen during training).

    Returns dict of model_name → {accuracy, log_loss, brier_score}
    """
    from sklearn.metrics import accuracy_score, log_loss, brier_score_loss

    logger.info(f"\nEvaluating on WC {holdout_year} holdout ...")

    # Build holdout features
    holdout_df = build_training_data(
        df, shootouts_df,
        train_start_year=holdout_year,
        train_end_year=holdout_year,
        wc_only=True,
    )

    if holdout_df.empty:
        logger.warning("No holdout data — check WC year filter")
        return {}

    X_val, y_val = get_X_y(holdout_df)
    logger.info(f"  Holdout: {len(X_val)} WC {holdout_year} matches")

    results = {}
    for name, model in models.items():
        try:
            y_pred       = model.predict(X_val)
            y_pred_proba = model.predict_proba(X_val)

            acc         = accuracy_score(y_val, y_pred)
            ll          = log_loss(y_val, y_pred_proba)
            # Brier for home win (class 0)
            brier       = brier_score_loss(
                (y_val == 0).astype(int),
                y_pred_proba[:, 0]
            )

            results[name] = {
                "accuracy":    round(acc, 4),
                "log_loss":    round(ll, 4),
                "brier_score": round(brier, 4),
            }
            logger.info(
                f"  {name:<12} acc={acc:.3f}  log_loss={ll:.3f}  brier={brier:.3f}"
            )
        except Exception as e:
            logger.error(f"  {name} evaluation failed: {e}")

    return results


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train WC 2026 prediction models")
    parser.add_argument("--validate",    action="store_true", help="Evaluate on WC 2022 holdout")
    parser.add_argument("--qualifiers",  action="store_true", help="Include qualifier matches")
    parser.add_argument("--wc-only",     action="store_true", help="Use WC matches only (smaller but purer)")
    parser.add_argument("--start-year",  type=int, default=2006, help="Training start year")
    parser.add_argument("--end-year",    type=int, default=2021, help="Training end year")
    args = parser.parse_args()

    logger.info("Loading data ...")
    df        = fetch_results()
    shootouts = fetch_shootouts()

    # ── Build training data ───────────────────────────────────────────────────
    train_df = build_training_data(
        df, shootouts,
        train_start_year=args.start_year,
        train_end_year=args.end_year,
        include_qualifiers=args.qualifiers,
        wc_only=args.wc_only,
    )

    if train_df.empty:
        logger.error("No training data built — check parameters")
        sys.exit(1)

    # Save feature column list — exclude metadata cols that aren't real features.
    # match_year is kept intentionally: build_match_features now always populates it.
    # If you add new metadata columns to build_training_data, exclude them here too.
    exclude = {"outcome", "tournament"}
    numeric_cols = [c for c in get_numeric_feature_columns(train_df) if c not in exclude]
    save_feature_columns(numeric_cols)

    # ── Split by stage ────────────────────────────────────────────────────────
    group_mask   = train_df.get("stage_group", pd.Series(1, index=train_df.index)).astype(bool)
    group_df     = train_df[train_df.get("stage_group", 1) == 1] if "stage_group" in train_df else train_df
    knockout_df  = train_df[train_df.get("stage_knockout", 0) == 1] if "stage_knockout" in train_df else train_df

    logger.info(f"\nGroup stage matches: {len(group_df):,}")
    logger.info(f"Knockout matches:     {len(knockout_df):,}")

    # Use full training set if splits too small
    if len(group_df) < 50:
        logger.warning("Too few group stage matches — using full set for group model")
        group_df = train_df
    if len(knockout_df) < 30:
        logger.warning("Too few knockout matches — using full set for knockout model")
        knockout_df = train_df

    # ── Train models ──────────────────────────────────────────────────────────
    group_models   = train_models(group_df,   stage_type="group")
    knockout_models = train_models(knockout_df, stage_type="knockout")

    # ── Save models ───────────────────────────────────────────────────────────
    logger.info("\nSaving models ...")
    save_models(group_models,   "group_stage")
    save_models(knockout_models, "knockout")

    # ── Validate on WC 2022 ───────────────────────────────────────────────────
    if args.validate:
        results = evaluate_on_holdout(group_models, df, shootouts, holdout_year=2022)
        logger.info("\nWC 2022 holdout results (group stage models):")
        for name, metrics in results.items():
            logger.info(f"  {name}: {metrics}")

    logger.info("\n✓ Training complete")
    logger.info(f"  Next step: python -m src.models.ensemble")
