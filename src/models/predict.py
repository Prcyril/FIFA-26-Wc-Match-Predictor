"""
predict.py
──────────
Generate calibrated predictions for given fixtures.

Entry point for all prediction calls — both pre-tournament batch
predictions and daily live predictions during the tournament.

Output per match:
  prob_home_win, prob_draw, prob_away_win   : calibrated probabilities
  predicted_outcome                          : most likely result
  confidence_tier                            : HIGH / MED / LOW / TOSS
  ci_lower_home, ci_upper_home              : 95% CI for home win prob
  market_disagreement_score                  : vs Pinnacle (if odds available)
  flagged_disagreement                       : True if > 10pp from Pinnacle

Usage:
    python -m src.models.predict    # predict all today's WC fixtures
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
import config_template as config

from src.models.train     import load_models, load_feature_columns, OUTCOME_LABELS
from src.models.ensemble  import stack_predictions, load_meta_learner
from src.models.calibrate import (
    apply_calibration, load_calibrator, get_confidence_tier,
    get_prediction_confidence_interval,
)
from src.features.odds_features import compute_market_disagreement
from src.models.shootout import predict_shootout_winner, load_shootout_model

logger = logging.getLogger(__name__)

# Shootout records — loaded once on first knockout prediction
_SHOOTOUT_RECORDS: dict | None = None

def _get_shootout_records() -> dict:
    global _SHOOTOUT_RECORDS
    if _SHOOTOUT_RECORDS is None:
        _SHOOTOUT_RECORDS = load_shootout_model()
    return _SHOOTOUT_RECORDS


def _compute_et_penalties(
    team_a: str,
    team_b: str,
    prob_home: float,
    prob_draw: float,
    prob_away: float,
) -> dict:
    """
    For knockout matches: redistribute draw probability via shootout model.

    A draw at 90 minutes goes to extra time then penalties.
    We use historical shootout win rates (Bayesian-shrunk) to split
    the draw probability between the two teams.

    Returns dict with:
        prob_home_win_et   : P(team_a wins including ET/penalties)
        prob_away_win_et   : P(team_b wins including ET/penalties)
        shootout_win_prob_a: P(team_a wins if it goes to shootout)
        et_note            : human-readable note
    """
    records = _get_shootout_records()
    rec_a   = records.get(team_a, {"win_rate": 0.5, "experience": 0})
    rec_b   = records.get(team_b, {"win_rate": 0.5, "experience": 0})

    feat = {
        "shootout_win_rate_a":   rec_a["win_rate"],
        "shootout_win_rate_b":   rec_b["win_rate"],
        "shootout_experience_a": rec_a["experience"],
        "shootout_experience_b": rec_b["experience"],
    }
    so = predict_shootout_winner(team_a, team_b, feat)
    so_prob_a = so["shootout_win_prob_a"]
    so_prob_b = so["shootout_win_prob_b"]

    # Redistribute draw probability through shootout
    prob_home_et = prob_home + prob_draw * so_prob_a
    prob_away_et = prob_away + prob_draw * so_prob_b

    return {
        "prob_home_win_et":    round(prob_home_et, 4),
        "prob_away_win_et":    round(prob_away_et, 4),
        "shootout_win_prob_a": round(so_prob_a, 4),
        "shootout_win_prob_b": round(so_prob_b, 4),
        "shootout_method":     so["method"],
    }
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)


def load_all_models(stage_type: str) -> tuple[dict, object, dict]:
    """
    Load base models, meta-learner, and calibrators for a stage type.

    Returns (base_models, meta_learner, calibrators)
    Raises FileNotFoundError if any component is missing.
    """
    base_models = load_models(stage_type)
    if not base_models:
        raise FileNotFoundError(f"No base models found for {stage_type}")

    meta     = load_meta_learner(stage_type)
    cal      = load_calibrator(stage_type)
    return base_models, meta, cal


def predict_match(
    features: dict,
    stage_type: str = "group_stage",
    base_models: dict | None = None,
    meta_learner=None,
    calibrators: dict | None = None,
    feat_cols: list[str] | None = None,
    compute_ci: bool = False,
) -> dict:
    """
    Generate a calibrated prediction for a single match.

    Parameters
    ----------
    features    : feature dict from build_match_features()
    stage_type  : 'group_stage' or 'knockout'
    base_models, meta_learner, calibrators : pre-loaded models (loaded if None)
    feat_cols   : ordered list of feature columns (loaded if None)
    compute_ci  : whether to compute bootstrap confidence interval (slower)

    Returns
    -------
    dict with prediction results
    """
    # Load models if not pre-loaded
    if base_models is None or meta_learner is None or calibrators is None:
        base_models, meta_learner, calibrators = load_all_models(stage_type)

    if feat_cols is None:
        feat_cols = load_feature_columns()

    # Build feature row
    X = pd.DataFrame([features])

    # Align columns — fill missing with 0
    for col in feat_cols:
        if col not in X.columns:
            X[col] = 0
    X = X[feat_cols].astype(float)

    # Stacked prediction → calibrated probabilities
    stacked   = stack_predictions(base_models, X)
    raw_proba = meta_learner.predict_proba(stacked)           # (1, 3)
    cal_proba = apply_calibration(calibrators, raw_proba)[0]  # (3,)

    prob_home = float(cal_proba[0])
    prob_draw = float(cal_proba[1])
    prob_away = float(cal_proba[2])
    prob_max  = max(prob_home, prob_draw, prob_away)

    # Entropy of distribution (higher = more uncertain)
    proba_arr = np.array([prob_home, prob_draw, prob_away])
    entropy   = float(-np.sum(proba_arr * np.log(proba_arr + 1e-10)))

    predicted_outcome = OUTCOME_LABELS[int(np.argmax(cal_proba))]
    confidence_tier   = get_confidence_tier(prob_max, entropy)

    result = {
        "team_a":             features.get("team_a", ""),
        "team_b":             features.get("team_b", ""),
        "match_date":         features.get("match_date", ""),
        "stage":              features.get("stage", ""),
        "prob_home_win":      round(prob_home, 4),
        "prob_draw":          round(prob_draw, 4),
        "prob_away_win":      round(prob_away, 4),
        "predicted_outcome":  predicted_outcome,
        "confidence_tier":    confidence_tier,
        "prob_entropy":       round(entropy, 4),
    }

    # Bootstrap confidence interval
    if compute_ci:
        ci = get_prediction_confidence_interval(base_models, X, n_bootstrap=100)
        result.update(ci)

    # Market disagreement (if odds available in features)
    odds_features = {k: features.get(k) for k in [
        "has_pinnacle", "pinnacle_prob_a", "pinnacle_prob_draw", "pinnacle_prob_b",
    ]}
    disagreement = compute_market_disagreement(
        prob_home, prob_draw, prob_away, odds_features
    )
    result.update(disagreement)

    # ET/penalties for knockout matches
    is_knockout = bool(features.get("stage_knockout", 0))
    if is_knockout and prob_draw > 0:
        team_a_name = features.get("team_a", "")
        team_b_name = features.get("team_b", "")
        et = _compute_et_penalties(team_a_name, team_b_name, prob_home, prob_draw, prob_away)
        result.update(et)
        # Predicted winner including ET/penalties
        if et["prob_home_win_et"] >= et["prob_away_win_et"]:
            result["predicted_winner_et"] = team_a_name
        else:
            result["predicted_winner_et"] = team_b_name

    return result


def predict_fixtures(
    feature_df: pd.DataFrame,
    stage_type: str = "group_stage",
    compute_ci: bool = False,
) -> pd.DataFrame:
    """
    Generate predictions for a batch of fixtures from a feature DataFrame.

    Parameters
    ----------
    feature_df  : DataFrame with one row per match (from feature_pipeline)
    stage_type  : 'group_stage' or 'knockout', or 'auto' to detect per row
    compute_ci  : compute bootstrap CIs (slower — use for important matches only)

    Returns
    -------
    pd.DataFrame with prediction results
    """
    # Load models once
    try:
        gs_models  = load_all_models("group_stage")
        ko_models  = load_all_models("knockout")
        feat_cols  = load_feature_columns()
    except FileNotFoundError as e:
        logger.error(f"Models not found: {e}. Run train.py → ensemble.py → calibrate.py first.")
        return pd.DataFrame()

    predictions = []

    for _, row in feature_df.iterrows():
        features = row.to_dict()

        # Auto-detect stage from features
        if stage_type == "auto":
            is_knockout = features.get("stage_knockout", 0)
            models_tuple = ko_models if is_knockout else gs_models
            st = "knockout" if is_knockout else "group_stage"
        else:
            models_tuple = gs_models if stage_type == "group_stage" else ko_models
            st = stage_type

        bm, meta, cal = models_tuple

        try:
            pred = predict_match(
                features, st,
                base_models=bm,
                meta_learner=meta,
                calibrators=cal,
                feat_cols=feat_cols,
                compute_ci=compute_ci,
            )
            predictions.append(pred)
        except Exception as e:
            logger.error(f"Prediction failed for {features.get('team_a')} vs {features.get('team_b')}: {e}")

    return pd.DataFrame(predictions)


def format_prediction_report(pred: dict) -> str:
    """Format a single prediction as a human-readable string."""
    team_a    = pred.get("team_a", "Team A")
    team_b    = pred.get("team_b", "Team B")
    prob_home = pred.get("prob_home_win", 0)
    prob_draw = pred.get("prob_draw", 0)
    prob_away = pred.get("prob_away_win", 0)
    outcome   = pred.get("predicted_outcome", "?")
    tier      = pred.get("confidence_tier", "?")

    # Map outcome to description
    outcome_str = {
        "home_win":  f"{team_a} WIN",
        "draw":      "DRAW",
        "away_win":  f"{team_b} WIN",
    }.get(outcome, outcome)

    # CI if available
    ci_str = ""
    if "ci_lower_home" in pred:
        ci_str = f"  CI: [{pred['ci_lower_home']:.0%}–{pred['ci_upper_home']:.0%}]"

    # Disagreement flag
    flag_str = " ⚑ FLAGGED" if pred.get("flagged_disagreement") else ""

    lines = [
        f"{'─'*52}",
        f"  {team_a:<20} vs  {team_b}",
        f"  {pred.get('match_date','')}  [{pred.get('stage','')}]",
        f"",
        f"  {team_a+' WIN':<15} {prob_home:.0%}",
        f"  {'DRAW':<15} {prob_draw:.0%}",
        f"  {team_b+' WIN':<15} {prob_away:.0%}",
        f"",
        f"  Prediction: {outcome_str}  [{tier}]{ci_str}{flag_str}",
    ]

    # ET/penalties block for knockout matches
    prob_home_et = pred.get("prob_home_win_et")
    prob_away_et = pred.get("prob_away_win_et")
    if prob_home_et is not None and prob_away_et is not None:
        winner_et = pred.get("predicted_winner_et", "?")
        so_method = pred.get("shootout_method", "")
        so_prob_a = pred.get("shootout_win_prob_a", 0.5)
        lines += [
            f"",
            f"  {'─'*48}",
            f"  Including ET / Penalties:",
            f"  {team_a+' WIN':<15} {prob_home_et:.0%}",
            f"  {team_b+' WIN':<15} {prob_away_et:.0%}",
            f"  ↳ If penalties: {team_a} {so_prob_a:.0%} / {team_b} {1-so_prob_a:.0%}  [{so_method}]",
            f"  Advances: {winner_et}",
        ]

    return "\n".join(lines)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    from src.data.fetch_results  import fetch_results, fetch_shootouts
    from src.data.fetch_fixtures import fetch_fixtures, parse_fixtures, get_todays_fixtures
    from src.features.feature_pipeline import build_match_features, build_feature_matrix
    from src.features.elo_features     import load_elo_state
    from src.features.squad_features   import load_squad_data
    from src.features.venue_features   import load_venue_metadata

    parser = argparse.ArgumentParser(description="Generate WC 2026 predictions")
    parser.add_argument("--today",   action="store_true", help="Predict today's fixtures only")
    parser.add_argument("--match",   nargs=4, metavar=("TEAM_A", "TEAM_B", "DATE", "STAGE"),
                        help="Predict a specific match")
    parser.add_argument("--ci",      action="store_true", help="Compute confidence intervals")
    args = parser.parse_args()

    df        = fetch_results()
    shootouts = fetch_shootouts()
    elo_state = load_elo_state()
    squad_data = load_squad_data()
    venue_meta = load_venue_metadata()

    if args.match:
        team_a, team_b, date_str, stage = args.match
        features = build_match_features(
            df=df, shootouts_df=shootouts,
            team_a=team_a, team_b=team_b,
            match_date=pd.Timestamp(date_str),
            stage_raw=stage,
            elo_state=elo_state,
            squad_data=squad_data,
            venue_metadata=venue_meta,
        )
        st = "knockout" if features.get("stage_knockout") else "group_stage"
        pred = predict_match(features, st, compute_ci=args.ci)
        print(format_prediction_report(pred))

    else:
        # Load fixtures
        fixtures_raw = fetch_fixtures()
        if not fixtures_raw:
            print("No fixture data available")
            sys.exit(1)

        fixtures = get_todays_fixtures(fixtures_raw) if args.today else parse_fixtures(fixtures_raw)
        if not fixtures:
            print("No fixtures to predict")
            sys.exit(0)

        print(f"\nGenerating predictions for {len(fixtures)} fixture(s) ...\n")

        feat_df = build_feature_matrix(df, shootouts, fixtures)
        if feat_df.empty:
            print("Feature matrix empty — check data")
            sys.exit(1)

        preds_df = predict_fixtures(feat_df, stage_type="auto", compute_ci=args.ci)
        if preds_df.empty:
            print("No predictions generated — check models")
            sys.exit(1)

        for _, pred in preds_df.iterrows():
            print(format_prediction_report(pred.to_dict()))
        print()