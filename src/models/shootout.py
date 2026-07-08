"""
shootout.py
───────────
Penalty shootout sub-model for QF, SF and Final simulations.

~25-30% of knockout games from QF onwards go to penalties.
Ignoring this produces wrong tournament survival probabilities.

Model approach:
  - Primary signal: historical shootout win rate per team
  - Secondary signals: psychological pressure proxy, recent form
  - Falls back to 50/50 if no data available for either team

Inputs (from confederation_features.py):
  shootout_win_rate_{a|b}    historical win rate
  shootout_experience_{a|b}  number of shootouts faced

Saved to:
  models/shootout/shootout_model.pkl

Usage:
    from src.models.shootout import predict_shootout_winner
    winner_prob_a = predict_shootout_winner("France", "Portugal", features)
"""

import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

# ── Minimum experience threshold ──────────────────────────────────────────────
# If a team has fewer shootouts than this, we trust the prior less
MIN_EXPERIENCE_THRESHOLD = 3


def predict_shootout_winner(
    team_a: str,
    team_b: str,
    features: dict,
) -> dict:
    """
    Predict the probability that team_a wins a penalty shootout.

    Uses a Bayesian approach: prior = 0.5, update with historical record.
    Teams with more experience get their historical rate weighted more.

    Parameters
    ----------
    team_a, team_b : canonical team names
    features       : feature dict containing shootout stats

    Returns
    -------
    dict with:
        shootout_win_prob_a   : probability team_a wins the shootout
        shootout_win_prob_b   : probability team_b wins the shootout
        method                : 'historical' | 'prior' | 'blended'
    """
    rate_a  = features.get("shootout_win_rate_a", 0.5)
    rate_b  = features.get("shootout_win_rate_b", 0.5)
    exp_a   = features.get("shootout_experience_a", 0)
    exp_b   = features.get("shootout_experience_b", 0)

    # Bayesian shrinkage: blend historical rate with 0.5 prior
    # Weight increases with experience
    prior_weight = 3   # equivalent to 3 shootouts of prior belief at 50%

    def shrunk_rate(rate: float, experience: int) -> float:
        """Shrink historical rate toward 0.5 prior based on experience."""
        n = experience + prior_weight
        return (rate * experience + 0.5 * prior_weight) / n

    shrunk_a = shrunk_rate(rate_a, exp_a)
    shrunk_b = shrunk_rate(rate_b, exp_b)

    # Determine method label
    if exp_a >= MIN_EXPERIENCE_THRESHOLD and exp_b >= MIN_EXPERIENCE_THRESHOLD:
        method = "historical"
    elif exp_a >= MIN_EXPERIENCE_THRESHOLD or exp_b >= MIN_EXPERIENCE_THRESHOLD:
        method = "blended"
    else:
        method = "prior"

    # Normalise: team_a win probability = shrunk_a / (shrunk_a + shrunk_b)
    total = shrunk_a + shrunk_b
    prob_a = shrunk_a / total if total > 0 else 0.5
    prob_b = 1.0 - prob_a

    return {
        "shootout_win_prob_a": round(prob_a, 4),
        "shootout_win_prob_b": round(prob_b, 4),
        "shootout_rate_a_raw": round(rate_a, 4),
        "shootout_rate_b_raw": round(rate_b, 4),
        "shootout_exp_a":      exp_a,
        "shootout_exp_b":      exp_b,
        "method":              method,
    }


def sample_shootout_winner(
    team_a: str,
    team_b: str,
    features: dict,
    rng: np.random.Generator | None = None,
) -> str:
    """
    Sample a shootout winner (for Monte Carlo simulation).

    Returns team_a or team_b canonical name.
    """
    if rng is None:
        rng = np.random.default_rng()

    pred = predict_shootout_winner(team_a, team_b, features)
    prob_a = pred["shootout_win_prob_a"]

    return team_a if rng.random() < prob_a else team_b


def get_all_shootout_records(shootouts_df: pd.DataFrame) -> dict[str, dict]:
    """
    Pre-compute shootout records for all teams in the shootouts dataframe.

    Returns dict: team_name → {win_rate, experience}
    """
    teams = set(shootouts_df["home_team"]) | set(shootouts_df["away_team"])
    records = {}

    for team in teams:
        mask = (
            (shootouts_df["home_team"] == team) |
            (shootouts_df["away_team"] == team)
        )
        team_shootouts = shootouts_df[mask]
        n = len(team_shootouts)
        if n == 0:
            records[team] = {"win_rate": 0.5, "experience": 0}
        else:
            wins = (team_shootouts["winner"] == team).sum()
            records[team] = {
                "win_rate":   round(wins / n, 4),
                "experience": n,
            }

    return records


def save_shootout_model(records: dict) -> None:
    """Save shootout records to models/shootout/."""
    path = Path(config.MODELS_DIR) / "shootout" / "shootout_model.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(records, f)
    logger.info(f"Shootout model saved → {path}")


def load_shootout_model() -> dict:
    """Load saved shootout records."""
    path = Path(config.MODELS_DIR) / "shootout" / "shootout_model.pkl"
    if not path.exists() or path.stat().st_size == 0:
        logger.warning("Shootout model not found — using 50/50 priors")
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    from src.data.fetch_results import fetch_shootouts

    shootouts = fetch_shootouts()
    records   = get_all_shootout_records(shootouts)
    save_shootout_model(records)

    print(f"\nShootout records computed: {len(records)} teams\n")

    # Test predictions for some classic shootout rivalries
    test_pairs = [
        ("Argentina", "France"),    # 2022 WC Final
        ("England",   "Italy"),     # EURO 2020 Final
        ("Germany",   "Argentina"), # 2006 QF
        ("Brazil",    "Paraguay"),  # Copa América
        ("Spain",     "Switzerland"), # EURO 2020
    ]

    print("Shootout predictions (pre-tournament):\n")
    for a, b in test_pairs:
        # Build minimal features from records
        rec_a = records.get(a, {"win_rate": 0.5, "experience": 0})
        rec_b = records.get(b, {"win_rate": 0.5, "experience": 0})
        features = {
            "shootout_win_rate_a":    rec_a["win_rate"],
            "shootout_win_rate_b":    rec_b["win_rate"],
            "shootout_experience_a":  rec_a["experience"],
            "shootout_experience_b":  rec_b["experience"],
        }
        pred = predict_shootout_winner(a, b, features)
        print(
            f"  {a:<20} vs {b:<20} | "
            f"{a}: {pred['shootout_win_prob_a']:.0%}  "
            f"{b}: {pred['shootout_win_prob_b']:.0%}  "
            f"[{pred['method']}]  "
            f"exp=({pred['shootout_exp_a']}/{pred['shootout_exp_b']})"
        )
