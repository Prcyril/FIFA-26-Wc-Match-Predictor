"""
updater/bayesian_updater.py
────────────────────────────
Bayesian team belief distribution updating — runs after every match.

Maintains a Gaussian distribution over each team's "true strength" (mu, sigma).
After each match, the posterior is updated using the observed performance.

Key properties:
  - Teams with sparse data (Panama) have wide sigma → update faster from WC results
  - Teams with rich history (Brazil, France) have narrow sigma → prior trusted more
  - Match importance weights: group game 1.2×, knockout 1.5×

State file: data/processed/team_beliefs.json
  Keys: team_name → {mu, sigma, matches_observed, last_updated}

From PLAN.md §5.2.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

# Sigma prior: narrow for established teams, wide for low-data teams
DEFAULT_SIGMA_BY_DATA = {
    "high":   0.15,   # Brazil, France, Germany (lots of WC data)
    "medium": 0.25,   # Morocco, Japan, Australia
    "low":    0.35,   # Panama, Fiji, Suriname (little WC history)
}

# Teams with historically rich WC data
HIGH_DATA_TEAMS = {
    "Brazil", "Germany", "France", "Argentina", "Italy", "Spain",
    "England", "Netherlands", "Portugal", "Belgium", "Uruguay",
    "Mexico", "United States", "Croatia", "Japan", "South Korea",
}

LOW_DATA_TEAMS = {
    "Panama", "Fiji", "New Zealand", "Suriname", "Bolivia",
    "Curaçao", "Haiti", "El Salvador", "Guatemala",
}


def get_prior_sigma(team: str) -> float:
    """Return initial uncertainty (sigma) for a team based on WC history."""
    if team in HIGH_DATA_TEAMS:
        return DEFAULT_SIGMA_BY_DATA["high"]
    elif team in LOW_DATA_TEAMS:
        return DEFAULT_SIGMA_BY_DATA["low"]
    else:
        return DEFAULT_SIGMA_BY_DATA["medium"]


def load_team_beliefs() -> dict[str, dict]:
    """Load team belief distributions from state file."""
    path = Path(config.PROCESSED_DIR) / "team_beliefs.json"
    if not path.exists() or path.stat().st_size == 0:
        logger.warning("team_beliefs.json not found or empty — returning empty beliefs")
        return {}
    return json.loads(path.read_text())


def save_team_beliefs(beliefs: dict[str, dict]) -> None:
    """Save updated team beliefs to state file."""
    path = Path(config.PROCESSED_DIR) / "team_beliefs.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(beliefs, indent=2, ensure_ascii=False))


def initialise_beliefs(teams: list[str], elo_state: dict[str, float]) -> dict[str, dict]:
    """
    Initialise belief distributions for a list of teams.

    Prior mu is derived from ELO rating (normalised to ~0-3 scale).
    Prior sigma depends on team's historical data richness.

    Parameters
    ----------
    teams     : list of canonical team names
    elo_state : current ELO ratings dict

    Returns
    -------
    beliefs dict: team_name → {mu, sigma, matches_observed, last_updated}
    """
    beliefs = {}
    for team in teams:
        elo  = elo_state.get(team, 1750.0)
        mu   = elo / 1000.0   # scale: ~1.6–2.3 for typical WC teams
        sigma = get_prior_sigma(team)

        beliefs[team] = {
            "mu":               mu,
            "sigma":            sigma,
            "matches_observed": 0,
            "last_updated":     None,
        }

    return beliefs


def update_belief(
    belief: dict,
    observed_performance: float,
    match_importance: float = 1.2,
    observation_noise: float | None = None,
) -> dict:
    """
    Bayesian update for a team's belief distribution.

    Uses Gaussian conjugate update:
      posterior_mu    = (prior_precision * prior_mu + obs_precision * observation) / (prior_precision + obs_precision)
      posterior_sigma = sqrt(1 / (prior_precision + obs_precision))

    Parameters
    ----------
    belief               : current belief dict {mu, sigma, ...}
    observed_performance : xG-based performance score (or points-based proxy)
    match_importance     : weight multiplier (group=1.2, knockout=1.5)
    observation_noise    : uncertainty in observation (from config if None)

    Returns
    -------
    Updated belief dict
    """
    noise = observation_noise or config.OBSERVATION_NOISE

    prior_mu    = belief["mu"]
    prior_sigma = belief["sigma"]

    # Precision = 1/variance
    prior_precision = 1 / (prior_sigma ** 2)
    obs_precision   = match_importance / (noise ** 2)

    # Bayesian update
    posterior_mu    = (prior_precision * prior_mu + obs_precision * observed_performance) / \
                      (prior_precision + obs_precision)
    posterior_sigma = np.sqrt(1 / (prior_precision + obs_precision))

    return {
        "mu":               round(posterior_mu, 4),
        "sigma":            round(posterior_sigma, 4),
        "matches_observed": belief.get("matches_observed", 0) + 1,
        "last_updated":     datetime.now(timezone.utc).isoformat(),
    }


def performance_score_from_match(
    team: str,
    match: dict,
    xg_data: dict | None = None,
) -> float:
    """
    Compute a performance score for a team from a match result.

    Primary: xG-based score (goals prevented/scored adjusted for xG)
    Fallback: points-based proxy (3/1/0) normalised to 0-1 scale

    Parameters
    ----------
    team    : canonical team name
    match   : match result dict {home_team, away_team, home_score, away_score, ...}
    xg_data : optional {home_xg, away_xg} dict from fetch_xg

    Returns
    -------
    float in ~[0, 3] range representing performance strength
    """
    home_team  = match.get("home_team")
    away_team  = match.get("away_team")
    home_score = match.get("home_score", 0) or 0
    away_score = match.get("away_score", 0) or 0

    is_home = (team == home_team)
    scored    = home_score if is_home else away_score
    conceded  = away_score if is_home else home_score

    if xg_data and xg_data.get("home_xg") is not None:
        # xG-based: normalise goals relative to xG
        home_xg = xg_data.get("home_xg", 0) or 0
        away_xg = xg_data.get("away_xg", 0) or 0
        team_xg = home_xg if is_home else away_xg
        # Performance = actual goals + xG (blend of what happened and what was deserved)
        performance = (scored + team_xg) / 2
    else:
        # Points proxy: 3=win, 1=draw, 0=loss, normalised to ~0-2 range
        if scored > conceded:
            performance = 2.0
        elif scored == conceded:
            performance = 1.0
        else:
            performance = 0.3

    return round(performance, 4)


def update_beliefs_after_matches(
    matches: list[dict],
    beliefs: dict[str, dict] | None = None,
    xg_cache: dict | None = None,
    stage: str = "group",
) -> dict[str, dict]:
    """
    Update team beliefs after a list of completed matches.

    Parameters
    ----------
    matches   : list of match result dicts
    beliefs   : current beliefs (loads from file if None)
    xg_cache  : optional xG data keyed by fixture_id
    stage     : 'group' or 'knockout' (determines match_importance)

    Returns
    -------
    Updated beliefs dict. Also written to disk.
    """
    if beliefs is None:
        beliefs = load_team_beliefs()

    match_importance = (
        config.MATCH_IMPORTANCE_KNOCKOUT if stage == "knockout"
        else config.MATCH_IMPORTANCE_GROUP
    )

    for match in matches:
        home_team = match.get("home_team", "")
        away_team = match.get("away_team", "")
        fixture_id = match.get("match_id")

        if not home_team or not away_team:
            continue

        # Get xG if available
        xg_data = None
        if xg_cache and fixture_id:
            xg_data = xg_cache.get(str(fixture_id))

        for team in [home_team, away_team]:
            if team not in beliefs:
                # Initialise with neutral prior
                beliefs[team] = {
                    "mu":               1.75,
                    "sigma":            get_prior_sigma(team),
                    "matches_observed": 0,
                    "last_updated":     None,
                }

            perf = performance_score_from_match(team, match, xg_data)
            old  = beliefs[team].copy()
            beliefs[team] = update_belief(beliefs[team], perf, match_importance)

            logger.info(
                f"Belief update: {team} μ {old['mu']:.3f}→{beliefs[team]['mu']:.3f}  "
                f"σ {old['sigma']:.3f}→{beliefs[team]['sigma']:.3f}  "
                f"(perf={perf:.2f})"
            )

    save_team_beliefs(beliefs)
    return beliefs


def get_belief_strength(team: str, beliefs: dict[str, dict] | None = None) -> float:
    """
    Return the current strength estimate (mu) for a team.
    Higher = stronger team. Roughly: 2.2+ = elite, 1.5- = minnow.
    """
    if beliefs is None:
        beliefs = load_team_beliefs()
    return beliefs.get(team, {}).get("mu", 1.75)


def get_belief_uncertainty(team: str, beliefs: dict[str, dict] | None = None) -> float:
    """Return current uncertainty (sigma) for a team."""
    if beliefs is None:
        beliefs = load_team_beliefs()
    return beliefs.get(team, {}).get("sigma", 0.25)


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.features.elo_features import load_elo_state
    from src.data.team_names       import get_all_wc_2026_teams

    elo_state = load_elo_state()
    wc_teams  = get_all_wc_2026_teams()

    beliefs = initialise_beliefs(wc_teams, elo_state)
    save_team_beliefs(beliefs)

    print(f"\nBayesian belief updater — initialised {len(beliefs)} teams\n")
    print("Sample beliefs:")
    for team in ["Brazil", "France", "Morocco", "Panama", "New Zealand"]:
        b = beliefs.get(team, {})
        print(
            f"  {team:<20} μ={b.get('mu', 0):.3f}  σ={b.get('sigma', 0):.3f}  "
            f"prior_type={'high' if team in HIGH_DATA_TEAMS else 'low' if team in LOW_DATA_TEAMS else 'medium'}"
        )

    # Simulate an update
    print("\nSimulating: Morocco beats France 1-0 in group stage ...")
    test_match = {
        "home_team": "Morocco", "away_team": "France",
        "home_score": 1, "away_score": 0,
        "match_id": 999,
    }
    beliefs_updated = update_beliefs_after_matches([test_match], beliefs.copy())

    for team in ["Morocco", "France"]:
        old = beliefs.get(team, {})
        new = beliefs_updated.get(team, {})
        print(
            f"  {team:<15} μ: {old.get('mu',0):.3f} → {new.get('mu',0):.3f}  "
            f"σ: {old.get('sigma',0):.3f} → {new.get('sigma',0):.3f}"
        )
