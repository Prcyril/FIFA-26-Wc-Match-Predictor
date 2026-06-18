"""
fetch_results.py
────────────────
Downloads and caches the martj42 international football results dataset.

Sources:
  - results.csv   : 49k+ international match results since 1872
  - shootouts.csv : all penalty shootout records

Both are from https://github.com/martj42/international_results
No auth required.

Usage:
    python -m src.data.fetch_results            # download / refresh both files
    python -m src.data.fetch_results --force    # force re-download even if cached
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd
import requests

# ── Path bootstrap (works whether run as module or script) ────────────────────
ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

# ── Source URLs ───────────────────────────────────────────────────────────────
RESULTS_URL   = "https://raw.githubusercontent.com/martj42/international_results/master/results.csv"
SHOOTOUTS_URL = "https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv"

# ── Expected columns ─────────────────────────────────────────────────────────
RESULTS_COLS   = ["date", "home_team", "away_team", "home_score", "away_score",
                  "tournament", "city", "country", "neutral"]
SHOOTOUTS_COLS = ["date", "home_team", "away_team", "winner", "first_shooter"]


def _download(url: str, dest: Path, force: bool = False) -> Path:
    """Download a CSV from URL to dest. Skips if dest exists and not forced."""
    if dest.exists() and not force:
        logger.info(f"Using cached file: {dest.name}  (use --force to re-download)")
        return dest

    logger.info(f"Downloading {url} ...")
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as e:
        logger.error(f"Download failed: {e}")
        raise

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    logger.info(f"Saved → {dest}  ({dest.stat().st_size / 1024:.1f} KB)")
    return dest


def _validate_results(df: pd.DataFrame) -> pd.DataFrame:
    """
    Type-cast, normalise, and validate the results dataframe.
    Returns cleaned df ready for feature engineering.
    """
    from src.data.team_names import normalise

    df["date"] = pd.to_datetime(df["date"])
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df["neutral"] = df["neutral"].astype(bool)

    # Normalise team names to canonical form
    df["home_team"] = df["home_team"].apply(normalise)
    df["away_team"] = df["away_team"].apply(normalise)

    # Drop rows with missing scores (incomplete matches)
    before = len(df)
    df = df.dropna(subset=["home_score", "away_score"])
    dropped = before - len(df)
    if dropped:
        logger.warning(f"Dropped {dropped} rows with missing scores")

    df = df.sort_values("date").reset_index(drop=True)
    return df


def _validate_shootouts(df: pd.DataFrame) -> pd.DataFrame:
    """Type-cast and normalise the shootouts dataframe."""
    from src.data.team_names import normalise

    df["date"] = pd.to_datetime(df["date"])
    df["home_team"] = df["home_team"].apply(normalise)
    df["away_team"] = df["away_team"].apply(normalise)
    df["winner"]    = df["winner"].apply(normalise)
    df = df.sort_values("date").reset_index(drop=True)
    return df


def fetch_results(force: bool = False) -> pd.DataFrame:
    """
    Download (if needed) and return the cleaned international results dataframe.

    Returns
    -------
    pd.DataFrame with columns: date, home_team, away_team, home_score,
        away_score, tournament, city, country, neutral
    """
    dest = Path(config.RAW_DIR) / "international_results.csv"
    _download(RESULTS_URL, dest, force=force)

    logger.info("Loading and validating results ...")
    df = pd.read_csv(dest, usecols=RESULTS_COLS, parse_dates=["date"])
    df = _validate_results(df)

    logger.info(
        f"Results loaded: {len(df):,} matches | "
        f"{df['date'].min().year}–{df['date'].max().year} | "
        f"{df['home_team'].nunique()} unique teams"
    )
    return df


def fetch_shootouts(force: bool = False) -> pd.DataFrame:
    """
    Download (if needed) and return the cleaned shootouts dataframe.

    Returns
    -------
    pd.DataFrame with columns: date, home_team, away_team, winner, first_shooter
    """
    dest = Path(config.RAW_DIR) / "shootout_results.csv"
    _download(SHOOTOUTS_URL, dest, force=force)

    logger.info("Loading and validating shootouts ...")
    df = pd.read_csv(dest)

    # Column names vary slightly in the shootouts file — handle both formats
    col_map = {}
    for col in df.columns:
        lc = col.lower().strip()
        if lc in ("date",):         col_map[col] = "date"
        elif lc == "home_team":     col_map[col] = "home_team"
        elif lc == "away_team":     col_map[col] = "away_team"
        elif lc == "winner":        col_map[col] = "winner"
        elif lc == "first_shooter": col_map[col] = "first_shooter"
    df = df.rename(columns=col_map)
    df = _validate_shootouts(df)

    logger.info(f"Shootouts loaded: {len(df):,} records")
    return df


def get_wc_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Filter results to FIFA World Cup matches only."""
    return df[df["tournament"] == "FIFA World Cup"].copy()


def get_competitive_matches(df: pd.DataFrame, since_year: int = 2010) -> pd.DataFrame:
    """
    Filter to competitive (non-friendly) matches from a given year.
    Useful for building the training feature matrix.
    """
    mask = (
        (df["tournament"] != "Friendly") &
        (df["date"].dt.year >= since_year)
    )
    return df[mask].copy()


def get_team_history(df: pd.DataFrame, team: str, since_year: int = 2018) -> pd.DataFrame:
    """Return all matches involving a given team since a year."""
    mask = (
        ((df["home_team"] == team) | (df["away_team"] == team)) &
        (df["date"].dt.year >= since_year)
    )
    return df[mask].sort_values("date").copy()


def get_h2h(df: pd.DataFrame, team_a: str, team_b: str) -> pd.DataFrame:
    """Return all head-to-head matches between two teams."""
    mask = (
        ((df["home_team"] == team_a) & (df["away_team"] == team_b)) |
        ((df["home_team"] == team_b) & (df["away_team"] == team_a))
    )
    return df[mask].sort_values("date").copy()


def get_tournament_weight(tournament: str) -> float:
    """Return the match importance weight for a given tournament name."""
    return config.TOURNAMENT_WEIGHTS.get(tournament, 0.5)


# ── CLI entry point ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download martj42 international football data")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    results   = fetch_results(force=args.force)
    shootouts = fetch_shootouts(force=args.force)

    # Quick summary
    wc_matches = get_wc_matches(results)
    print(f"\n{'─'*50}")
    print(f"Total matches loaded : {len(results):,}")
    print(f"WC matches only      : {len(wc_matches):,}")
    print(f"Shootout records     : {len(shootouts):,}")
    print(f"Date range           : {results['date'].min().date()} → {results['date'].max().date()}")
    print(f"{'─'*50}\n")
