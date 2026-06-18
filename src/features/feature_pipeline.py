"""
feature_pipeline.py
───────────────────
Assembles all feature modules into the final feature matrix.

This is the single entry point for feature construction.
Every model training and prediction call goes through here.

Usage:
    # Build pre-tournament feature matrix for all WC 2026 fixtures
    python -m src.features.feature_pipeline --pretournament

    # Build features for a single match (prediction)
    from src.features.feature_pipeline import build_match_features
    features = build_match_features(df, shootouts, "France", "Morocco",
                                    pd.Timestamp("2026-07-01"), ...)

Feature matrix columns (all numeric, NaN-safe):
    See FEATURE_COLUMNS list below for full reference.

Design rules:
    1. All string features (confederation) are one-hot encoded
    2. NaN values filled with appropriate neutral priors — model never sees NaN
    3. Live data (odds, xG) added if available; model degrades gracefully without
    4. All features named consistently: {feature}_{a|b} or {feature}_diff
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.features.form_features         import get_form_features
from src.features.h2h_features          import get_h2h_features
from src.features.elo_features          import get_elo_features, load_elo_state
from src.features.squad_features        import get_squad_features, load_squad_data
from src.features.tournament_features   import get_tournament_features
from src.features.venue_features        import get_venue_features, load_venue_metadata
from src.features.odds_features         import get_odds_features
from src.features.confederation_features import get_confederation_features

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# Confederations for one-hot encoding
CONFEDERATIONS = ["UEFA", "CONMEBOL", "CONCACAF", "CAF", "AFC", "OFC"]


def _one_hot_confederation(features: dict, suffix: str) -> dict:
    """
    Replace confederation_{a|b} string with one-hot columns.
    E.g. confederation_a='UEFA' → confederation_UEFA_a=1, confederation_CONMEBOL_a=0, ...
    """
    confed_key = f"confederation_{suffix}"
    confed_val = features.pop(confed_key, "UEFA")
    for c in CONFEDERATIONS:
        features[f"confed_{c.lower()}_{suffix}"] = int(confed_val == c)
    return features


def _fill_nans(features: dict) -> dict:
    """Replace None/NaN values with appropriate neutral priors."""
    neutral_fills = {
        # Odds
        "implied_prob_a":     0.33,
        "implied_prob_draw":  0.33,
        "implied_prob_b":     0.33,
        "pinnacle_prob_a":    0.33,
        "pinnacle_prob_draw": 0.33,
        "pinnacle_prob_b":    0.33,
        "market_confidence":  0.5,
        "vig":                0.05,
        # ELO
        "elo_a":              1750.0,
        "elo_b":              1750.0,
        "elo_diff":           0.0,
        "elo_win_prob_a":     0.5,
        "elo_momentum_a":     0.0,
        "elo_momentum_b":     0.0,
    }
    for key, val in features.items():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            features[key] = neutral_fills.get(key, 0)
    return features


def build_match_features(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    team_a: str,
    team_b: str,
    match_date: pd.Timestamp,
    stage_raw: str = "GROUP_STAGE",
    group_game_num: int = 1,
    venue_city: str = "",
    match_id: int | None = None,
    last_match_date_a: pd.Timestamp | None = None,
    last_match_date_b: pd.Timestamp | None = None,
    qualified_a: bool = False,
    qualified_b: bool = False,
    must_win_a: bool = False,
    must_win_b: bool = False,
    group_standings: dict | None = None,
    # Pre-loaded data (pass to avoid repeated disk reads in batch mode)
    elo_state: dict | None = None,
    squad_data: dict | None = None,
    venue_metadata: dict | None = None,
    odds_cache: dict | None = None,
) -> dict:
    """
    Build the complete feature vector for a single match.

    Parameters
    ----------
    df              : full international results dataframe
    shootouts_df    : shootout results dataframe
    team_a          : home/first team (canonical name)
    team_b          : away/second team (canonical name)
    match_date      : pd.Timestamp of match
    stage_raw       : API stage string (e.g. 'GROUP_STAGE', 'ROUND_OF_16')
    group_game_num  : 1/2/3 for group stage, 0 for knockouts
    venue_city      : match venue city name
    match_id        : optional API fixture ID for tracking
    last_match_*    : previous match dates for rest day calculation
    qualified_*/must_win_* : group stage status flags
    group_standings : live standings dict (optional)
    *_state/*_data  : pre-loaded dicts to avoid repeated disk I/O in batch mode

    Returns
    -------
    dict of all features (fully numeric, NaN-safe)
    """
    match_date_ts = pd.Timestamp(match_date)

    # ── 1. Form features ──────────────────────────────────────────────────────
    form = get_form_features(df, team_a, team_b, match_date_ts)

    # ── 2. Head-to-head features ──────────────────────────────────────────────
    h2h = get_h2h_features(df, team_a, team_b, match_date_ts)

    # ── 3. ELO features ───────────────────────────────────────────────────────
    elo = get_elo_features(df, team_a, team_b, match_date_ts, elo_state)

    # ── 4. Squad features ─────────────────────────────────────────────────────
    squad = get_squad_features(team_a, team_b, squad_data)

    # ── 5. Tournament context ─────────────────────────────────────────────────
    tournament = get_tournament_features(
        team_a, team_b, stage_raw, group_game_num,
        group_standings, qualified_a, qualified_b, must_win_a, must_win_b,
    )

    # ── 6. Venue & rest ───────────────────────────────────────────────────────
    venue = get_venue_features(
        team_a, team_b, venue_city, match_date_ts,
        last_match_date_a, last_match_date_b, venue_metadata,
    )

    # ── 7. Bookmaker odds ─────────────────────────────────────────────────────
    date_str = match_date_ts.strftime("%Y-%m-%d")
    odds = get_odds_features(team_a, team_b, date_str, odds_cache)

    # ── 8. Confederation & history ────────────────────────────────────────────
    confed = get_confederation_features(df, shootouts_df, team_a, team_b, match_date_ts)

    # ── Assemble ──────────────────────────────────────────────────────────────
    features = {
        "match_id":   match_id,
        "team_a":     team_a,
        "team_b":     team_b,
        "match_date": date_str,
        "stage":      stage_raw,
        "match_year": match_date_ts.year,   # needed — model trained with this column
    }
    features.update(form)
    features.update(h2h)
    features.update(elo)
    features.update(squad)
    features.update(tournament)
    features.update(venue)
    features.update(odds)
    features.update(confed)

    # One-hot encode confederation strings
    features = _one_hot_confederation(features, "a")
    features = _one_hot_confederation(features, "b")

    # Fill NaNs
    features = _fill_nans(features)

    return features


def build_feature_matrix(
    df: pd.DataFrame,
    shootouts_df: pd.DataFrame,
    fixtures: list[dict],
    group_standings: dict | None = None,
    results_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Build feature matrix for a list of fixtures.

    Parameters
    ----------
    df              : full international results dataframe
    shootouts_df    : shootout results dataframe
    fixtures        : list of fixture dicts (from fetch_fixtures.parse_fixtures)
    group_standings : live group standings (for qualification flags)
    results_df      : live WC results (for computing last match dates)

    Returns
    -------
    pd.DataFrame with one row per fixture, all features as columns.
    Also saves to data/processed/features_live.parquet (or pretournament).
    """
    # Pre-load all static data once
    elo_state    = load_elo_state()
    squad_data   = load_squad_data()
    venue_meta   = load_venue_metadata()

    # Build last-match-date lookup from live results
    last_match_lookup: dict[str, pd.Timestamp] = {}
    if results_df is not None and not results_df.empty:
        for _, row in results_df.sort_values("date").iterrows():
            ts = pd.Timestamp(row["date"])
            last_match_lookup[row["home_team"]] = ts
            last_match_lookup[row["away_team"]] = ts

    rows = []
    failed = 0

    for i, fixture in enumerate(fixtures):
        team_a   = fixture.get("home_team", "")
        team_b   = fixture.get("away_team", "")
        date_str = fixture.get("date", "")
        city     = fixture.get("venue_city", "")
        stage    = fixture.get("stage", "GROUP_STAGE")
        matchday = fixture.get("matchday") or 0
        match_id = fixture.get("match_id")

        if not team_a or not team_b or not date_str:
            logger.warning(f"Skipping fixture {i}: missing required fields")
            continue

        try:
            match_date = pd.Timestamp(date_str)
            group_game_num = int(matchday) if "GROUP" in str(stage).upper() else 0

            last_a = last_match_lookup.get(team_a)
            last_b = last_match_lookup.get(team_b)

            row = build_match_features(
                df=df,
                shootouts_df=shootouts_df,
                team_a=team_a,
                team_b=team_b,
                match_date=match_date,
                stage_raw=stage,
                group_game_num=group_game_num,
                venue_city=city or "",
                match_id=match_id,
                last_match_date_a=last_a,
                last_match_date_b=last_b,
                group_standings=group_standings,
                elo_state=elo_state,
                squad_data=squad_data,
                venue_metadata=venue_meta,
            )
            rows.append(row)

            if (i + 1) % 10 == 0:
                logger.info(f"  Built features for {i + 1}/{len(fixtures)} fixtures")

        except Exception as e:
            logger.error(f"Failed to build features for fixture {i} ({team_a} vs {team_b}): {e}")
            failed += 1

    if failed:
        logger.warning(f"{failed} fixtures failed feature construction")

    if not rows:
        logger.error("No features built — returning empty DataFrame")
        return pd.DataFrame()

    feature_df = pd.DataFrame(rows)

    # Save to parquet
    out_path = Path(config.PROCESSED_DIR) / "features_live.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(out_path, index=False)
    logger.info(f"Feature matrix saved → {out_path}  ({len(feature_df)} rows × {len(feature_df.columns)} cols)")

    return feature_df


def get_numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    """
    Return list of numeric feature columns suitable for model training.
    Excludes metadata columns (match_id, team names, date, stage).
    """
    exclude = {"match_id", "team_a", "team_b", "match_date", "stage",
               "outcome", "home_score", "away_score"}
    return [c for c in df.columns if c not in exclude and df[c].dtype in (float, int, np.float64, np.int64)]


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    from src.data.fetch_results  import fetch_results, fetch_shootouts
    from src.data.fetch_fixtures import fetch_fixtures, parse_fixtures, get_finished_matches

    parser = argparse.ArgumentParser(description="Build WC 2026 feature matrix")
    parser.add_argument("--pretournament", action="store_true",
                        help="Build pre-tournament matrix for all fixtures")
    parser.add_argument("--sample",       action="store_true",
                        help="Build features for a sample of 5 matches only (quick test)")
    args = parser.parse_args()

    print("Loading data...")
    df         = fetch_results()
    shootouts  = fetch_shootouts()

    fixtures_raw = fetch_fixtures()
    if not fixtures_raw:
        print("No fixture data — run fetch_fixtures first or add football-data.org key")
        sys.exit(1)

    all_fixtures = parse_fixtures(fixtures_raw)
    print(f"Loaded {len(all_fixtures)} fixtures")

    if args.sample:
        all_fixtures = all_fixtures[:5]
        print(f"Sample mode: building features for {len(all_fixtures)} fixtures")

    print("Building feature matrix...")
    feature_df = build_feature_matrix(df, shootouts, all_fixtures)

    if feature_df.empty:
        print("No features built.")
    else:
        numeric_cols = get_numeric_feature_columns(feature_df)
        print(f"\nFeature matrix: {len(feature_df)} rows × {len(feature_df.columns)} total columns")
        print(f"Numeric feature columns: {len(numeric_cols)}")
        print(f"\nSample (first 3 rows):")
        print(feature_df[["team_a", "team_b", "match_date", "elo_diff",
                           "form_pts_avg_a", "form_pts_avg_b",
                           "h2h_win_rate_a_alltime", "stage_ordinal"]].head(3).to_string(index=False))
