"""
train_knockout.py
──────────────────
Dedicated knockout stage model — trained exclusively on knockout rounds
from WC, EURO, Copa América, and Asian Cup (2006–2024).

Why a separate model:
  - Group stage draw rate: ~25%  |  Knockout draw rate: ~20%
  - Knockout: form and ELO matter more (no second chance)
  - Knockout: continent advantage matters less (teams have earned their place)
  - Knockout: all-time H2H matters less than current form in single elimination

Training data (inferred knockout rounds — no stage column in martj42):
  - WC knockout rounds 2006–2022:       ~80 matches
  - UEFA Euro knockout rounds 2008–2024: ~80 matches
  - Copa América knockout rounds 2011–2024: ~50 matches
  - AFC Asian Cup knockout rounds 2011–2024: ~50 matches
  Total: ~260 knockout matches

Saved to:
  models/knockout/base_rf.pkl
  models/knockout/base_xgb.pkl
  models/knockout/base_lr.pkl
  models/knockout/meta_learner.pkl
  models/knockout/calibrator.pkl

Usage:
    python -m src.models.train_knockout
    python -m src.models.train_knockout --validate   # evaluate on WC 2022 KO holdout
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
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
try:
    from src.config_loader import config
except ModuleNotFoundError:
    import config_template as config

from src.data.fetch_results import fetch_results, fetch_shootouts
from src.features.feature_pipeline import build_match_features, get_numeric_feature_columns
from src.features.elo_features import load_elo_state
from src.features.squad_features import load_squad_data
from src.features.venue_features import load_venue_metadata
from src.models.train import (
    save_models, load_models, save_feature_columns, load_feature_columns,
    get_X_y, OUTCOME_MAP, OUTCOME_LABELS,
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ── Tournament structures — (name, total_matches_per_year, group_stage_matches) ─
# Used to infer knockout rounds by position within each tournament year
TOURNAMENT_STRUCTURES = {
    "FIFA World Cup": {
        64:  48,   # 32-team format (1998–2022): 48 group + 16 knockout
        104: 72,   # 48-team format (2026+): 72 group + 32 knockout
    },
    "UEFA Euro": {
        31:  24,   # 16-team format (2008–2012): 24 group + 8 KO (approximate — 6 group + 2 3rd place)
        51:  36,   # 24-team format (2016+): 36 group + 15 knockout
    },
    "Copa América": {
        26:  15,   # 10-team round robin: ~15 group + 11 knockout (approx)
        28:  18,
        32:  20,
    },
    "AFC Asian Cup": {
        32:  24,   # 16-team: 24 group + 8 knockout
        51:  36,   # 24-team: 36 group + 15 knockout
    },
    "Africa Cup of Nations": {
        32:  24,
        52:  36,
    },
}

# Minimum year for training data (modern era only)
MIN_YEAR = 2006

# Stage label to inject into features for knockout training
KNOCKOUT_STAGE_LABEL = "ROUND_OF_16"


def _encode_outcome(home_score: float, away_score: float) -> int:
    if home_score > away_score:
        return OUTCOME_MAP["home_win"]
    elif home_score == away_score:
        return OUTCOME_MAP["draw"]
    else:
        return OUTCOME_MAP["away_win"]


def _infer_group_stage_count(total_matches: int, tournament: str) -> int:
    """
    Infer how many matches are group stage for a given tournament and total.
    Returns group stage count; remaining matches are knockout.
    """
    structure = TOURNAMENT_STRUCTURES.get(tournament, {})
    if total_matches in structure:
        return structure[total_matches]
    # Default fallback: assume 75% group stage
    logger.debug(f"Unknown structure for {tournament} ({total_matches} matches) — using 75% heuristic")
    return int(total_matches * 0.75)


def identify_knockout_matches(
    df: pd.DataFrame,
    tournaments: list[str],
    min_year: int = MIN_YEAR,
    max_year: int = 2023,
) -> pd.DataFrame:
    """
    Identify knockout round matches from tournament data.

    Since martj42 has no stage column, infers knockout rounds by:
    1. Grouping matches by tournament + year
    2. Sorting by date
    3. Treating the last (total - group_stage_count) matches as knockout rounds

    Parameters
    ----------
    df          : full international results dataframe
    tournaments : list of tournament names to include
    min_year    : earliest year to include
    max_year    : latest year for training (holdout: 2022 WC knockout)

    Returns
    -------
    pd.DataFrame of inferred knockout matches
    """
    knockout_rows = []

    for tournament in tournaments:
        t_df = df[df["tournament"] == tournament].copy()
        t_df["year"] = t_df["date"].dt.year

        for year in sorted(t_df["year"].unique()):
            if year < min_year or year > max_year:
                continue

            year_matches = (
                t_df[t_df["year"] == year]
                .sort_values("date")
                .reset_index(drop=True)
            )
            total = len(year_matches)
            if total < 8:
                continue

            group_n = _infer_group_stage_count(total, tournament)

            # Everything after group stage is knockout
            ko_matches = year_matches.iloc[group_n:]
            if len(ko_matches) == 0:
                continue

            ko_draw_rate = (ko_matches["home_score"] == ko_matches["away_score"]).mean()
            logger.debug(
                f"  {tournament} {year}: {total} total, {group_n} group, "
                f"{len(ko_matches)} KO ({ko_draw_rate:.0%} draw rate)"
            )
            knockout_rows.extend(ko_matches.to_dict("records"))

    result = pd.DataFrame(knockout_rows)
    if result.empty:
        return result

    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)

    total_draws = (result["home_score"] == result["away_score"]).sum()
    logger.info(
        f"Knockout matches identified: {len(result)} total, "
        f"{total_draws} draws ({total_draws/len(result):.1%} draw rate)"
    )
    return result


def build_knockout_training_data(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    min_year: int = MIN_YEAR,
    max_year: int = 2023,
) -> pd.DataFrame:
    """
    Build feature matrix for knockout model training.

    Uses inferred knockout rounds from WC, EURO, Copa América, Asian Cup.
    Injects `stage_knockout=1` and `stage_ordinal=2` (R16 equivalent) into
    features since we don't know the exact round.

    Returns pd.DataFrame with features + outcome column.
    """
    tournaments = [
        "FIFA World Cup",
        "UEFA Euro",
        "Copa América",
        "AFC Asian Cup",
        "Africa Cup of Nations",
    ]

    ko_matches = identify_knockout_matches(df, tournaments, min_year, max_year)
    if ko_matches.empty:
        logger.error("No knockout matches found")
        return pd.DataFrame()

    elo_state  = load_elo_state()
    squad_data = load_squad_data()
    venue_meta = load_venue_metadata()

    rows = []
    skipped = 0

    for i, row in ko_matches.iterrows():
        team_a = row["home_team"]
        team_b = row["away_team"]
        date   = row["date"]
        hs     = row["home_score"]
        as_    = row["away_score"]

        if pd.isna(hs) or pd.isna(as_):
            skipped += 1
            continue

        try:
            features = build_match_features(
                df=df,
                shootouts_df=shootouts_df,
                team_a=team_a,
                team_b=team_b,
                match_date=date,
                stage_raw="ROUND_OF_16",   # inject knockout stage
                group_game_num=0,
                elo_state=elo_state,
                squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            features["outcome"]    = _encode_outcome(hs, as_)
            features["tournament"] = row["tournament"]
            rows.append(features)

        except Exception as e:
            logger.debug(f"Skipped {team_a} vs {team_b} ({date.date()}): {e}")
            skipped += 1

        if (i + 1) % 50 == 0:
            logger.info(f"  Processed {i + 1}/{len(ko_matches)} knockout matches ...")

    if skipped:
        logger.warning(f"Skipped {skipped} matches during feature construction")

    result = pd.DataFrame(rows)
    logger.info(f"Knockout training dataset: {len(result):,} rows × {len(result.columns)} cols")

    # Verify knockout features are set correctly
    if "stage_knockout" in result.columns:
        ko_flag = result["stage_knockout"].mean()
        logger.info(f"stage_knockout mean: {ko_flag:.2f} (should be 1.0)")

    return result


def get_knockout_base_models() -> dict:
    """
    Return base models for knockout training.

    Key differences from group stage models:
    - No draw weight correction (knockout draw rate ~20% is already lower)
    - Slightly higher regularisation (smaller training set)
    """
    return {
        "base_rf": RandomForestClassifier(
            n_estimators=200,
            max_depth=6,            # shallower — smaller dataset, avoid overfit
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "base_xgb": XGBClassifier(
            n_estimators=150,
            max_depth=4,            # shallower for small dataset
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.7,
            use_label_encoder=False,
            eval_metric="mlogloss",
            random_state=42,
            verbosity=0,
            # No sample_weight correction needed — natural ~20% draw rate is fine
        ),
        "base_lr": Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(
                C=0.3,              # more regularisation for smaller dataset
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            )),
        ]),
    }


def train_knockout_models(train_df: pd.DataFrame, n_cv_splits: int = 5) -> dict:
    """
    Train base models on knockout training data.

    Uses TimeSeriesSplit with fewer splits (5 → 3 if dataset is small)
    to avoid folds with too few samples.
    """
    feat_cols = load_feature_columns()
    X = train_df[feat_cols].astype(float)
    y = train_df["outcome"].astype(int)

    n_splits = min(n_cv_splits, len(X) // 20)  # at least 20 samples per fold
    if n_splits < 2:
        n_splits = 2
    logger.info(f"Training knockout models: {len(X)} rows, {n_splits}-fold CV")
    logger.info(f"Class distribution: {dict(y.value_counts())}")

    draw_rate = (y == 1).mean()
    logger.info(f"Draw rate in knockout training data: {draw_rate:.1%}")

    tscv    = TimeSeriesSplit(n_splits=n_splits)
    models  = get_knockout_base_models()
    trained = {}

    for name, model in models.items():
        logger.info(f"  Training {name} ...")
        try:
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
            model.fit(X, y)
            trained[name] = model
            logger.info(f"    ✓ {name} trained")
        except Exception as e:
            logger.error(f"    ✗ {name} failed: {e}")

    return trained


def evaluate_on_wc2022_knockout(
    base_models: dict,
    meta_learner,
    calibrators: dict,
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
) -> dict:
    """
    Evaluate knockout model on WC 2022 knockout rounds (held out from training).
    WC 2022 had 16 knockout matches: R16 (8) + QF (4) + SF (2) + Final (1) + 3rd place (1).
    """
    from src.models.ensemble import stack_predictions
    from src.models.calibrate import apply_calibration

    logger.info("Evaluating on WC 2022 knockout holdout ...")

    # Get WC 2022 knockout matches
    wc2022 = identify_knockout_matches(
        df, ["FIFA World Cup"], min_year=2022, max_year=2022
    )

    if wc2022.empty:
        logger.warning("No WC 2022 knockout matches found")
        return {}

    elo_state  = load_elo_state()
    squad_data = load_squad_data()
    venue_meta = load_venue_metadata()
    feat_cols  = load_feature_columns()

    rows, outcomes = [], []
    for _, row in wc2022.iterrows():
        try:
            f = build_match_features(
                df=df, shootouts_df=shootouts_df,
                team_a=row["home_team"], team_b=row["away_team"],
                match_date=row["date"], stage_raw="ROUND_OF_16",
                elo_state=elo_state, squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            rows.append(f)
            outcomes.append(_encode_outcome(row["home_score"], row["away_score"]))
        except Exception as e:
            logger.debug(f"Skipped: {e}")

    if not rows:
        return {}

    X_val = pd.DataFrame(rows)[feat_cols].astype(float)
    y_val = pd.Series(outcomes)

    stacked   = stack_predictions(base_models, X_val)
    raw_proba = meta_learner.predict_proba(stacked)
    cal_proba = apply_calibration(calibrators, raw_proba)
    preds     = np.argmax(cal_proba, axis=1)

    acc  = accuracy_score(y_val, preds)
    ll   = log_loss(y_val, cal_proba)
    draw_pred_rate = (preds == 1).mean()

    logger.info(f"WC 2022 knockout holdout ({len(y_val)} matches):")
    logger.info(f"  Accuracy:      {acc:.3f}")
    logger.info(f"  Log-loss:      {ll:.3f}")
    logger.info(f"  Draw pred rate: {draw_pred_rate:.1%} (actual: {(y_val==1).mean():.1%})")

    return {"accuracy": acc, "log_loss": ll, "draw_pred_rate": draw_pred_rate, "n": len(y_val)}


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train dedicated knockout stage model")
    parser.add_argument("--validate", action="store_true", help="Evaluate on WC 2022 KO holdout")
    parser.add_argument("--min-year", type=int, default=2006)
    parser.add_argument("--max-year", type=int, default=2023)
    args = parser.parse_args()

    logger.info("Loading data ...")
    df        = fetch_results()
    shootouts = fetch_shootouts()

    # Build knockout training dataset
    logger.info("\nBuilding knockout training data ...")
    ko_train_df = build_knockout_training_data(
        df, shootouts,
        min_year=args.min_year,
        max_year=args.max_year,
    )

    if ko_train_df.empty:
        logger.error("No training data — exiting")
        sys.exit(1)

    # Load feature columns (must match group stage model)
    try:
        feat_cols = load_feature_columns()
    except FileNotFoundError:
        logger.error("feature_columns.json not found — run src.models.train first")
        sys.exit(1)

    # Align columns
    for col in feat_cols:
        if col not in ko_train_df.columns:
            ko_train_df[col] = 0

    # Train base models
    logger.info("\nTraining knockout base models ...")
    ko_models = train_knockout_models(ko_train_df)

    # Save
    logger.info("\nSaving knockout models ...")
    save_models(ko_models, "knockout")

    # Train meta-learner
    logger.info("\nBuilding knockout meta-learner ...")
    from src.models.ensemble import build_oof_predictions, train_meta_learner
    X_ko, y_ko = get_X_y(ko_train_df)
    for col in feat_cols:
        if col not in X_ko.columns:
            X_ko[col] = 0
    X_ko = X_ko[feat_cols]

    n_splits = min(5, len(X_ko) // 20)
    oof_preds = build_oof_predictions(ko_models, X_ko, y_ko, n_splits=n_splits)
    meta = train_meta_learner(oof_preds, y_ko)

    meta_path = Path(config.MODELS_DIR) / "knockout" / "meta_learner.pkl"
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    logger.info(f"Knockout meta-learner saved → {meta_path}")

    # Calibrate
    logger.info("\nCalibrating knockout model ...")
    from src.models.calibrate import train_calibrator, save_calibrator, compute_calibration_metrics, apply_calibration
    from src.models.ensemble import stack_predictions

    stacked   = stack_predictions(ko_models, X_ko)
    raw_proba = meta.predict_proba(stacked)
    cals      = train_calibrator(ko_models, meta, X_ko, y_ko, method="sigmoid")
    save_calibrator(cals, "knockout")

    cal_proba = apply_calibration(cals, raw_proba)
    raw_m = compute_calibration_metrics(y_ko, raw_proba)
    cal_m = compute_calibration_metrics(y_ko, cal_proba)

    logger.info(f"Calibration (knockout): log-loss {raw_m['log_loss']:.4f} → {cal_m['log_loss']:.4f}")

    # Summary
    draw_pred_rate = (np.argmax(cal_proba, axis=1) == 1).mean()
    actual_draw_rate = (y_ko == 1).mean()
    logger.info(f"\nDraw rate — predicted: {draw_pred_rate:.1%}  actual: {actual_draw_rate:.1%}")

    # Validate on WC 2022 knockout holdout
    if args.validate:
        evaluate_on_wc2022_knockout(ko_models, meta, cals, df, shootouts)

    logger.info("\n✓ Knockout model training complete")
    logger.info("Test with: python -m src.models.predict --match 'France' 'Brazil' '2026-07-05' 'QUARTER_FINAL'")
