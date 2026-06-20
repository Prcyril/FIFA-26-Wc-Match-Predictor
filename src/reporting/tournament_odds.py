"""
reporting/tournament_odds.py
─────────────────────────────
Formats Monte Carlo simulation results into tournament outright odds.

Reads from: data/processed/simulation_results.json
Outputs:
  - Tournament winner probabilities
  - Round-by-round survival probabilities
  - Most likely final matchups
  - Probability shifts vs previous run (day-over-day changes)

From PLAN.md §7.3 — re-run after each matchday and track shifts.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.simulation.monte_carlo import load_simulation_results

logger = logging.getLogger(__name__)

PREV_RESULTS_PATH = Path(config.PROCESSED_DIR) / "simulation_results_prev.json"
CURR_RESULTS_PATH = Path(config.PROCESSED_DIR) / "simulation_results.json"


def load_previous_results() -> dict | None:
    """Load simulation results from the previous run (yesterday's)."""
    if not PREV_RESULTS_PATH.exists() or PREV_RESULTS_PATH.stat().st_size == 0:
        return None
    return json.loads(PREV_RESULTS_PATH.read_text())


def archive_current_results() -> None:
    """Move current results to previous before running new simulation."""
    if CURR_RESULTS_PATH.exists():
        import shutil
        shutil.copy2(CURR_RESULTS_PATH, PREV_RESULTS_PATH)
        logger.debug("Archived current simulation results to prev")


def compute_probability_shifts(
    current: dict,
    previous: dict | None,
) -> dict[str, float]:
    """
    Compute day-over-day win probability shifts.

    Returns dict: team_name → change_in_win_prob (positive = improved)
    """
    if previous is None:
        return {}

    curr_probs = current.get("win_probs", {})
    prev_probs = previous.get("win_probs", {})

    shifts = {}
    for team in curr_probs:
        curr = curr_probs.get(team, 0)
        prev = prev_probs.get(team, 0)
        shift = curr - prev
        if abs(shift) > 0.001:   # only report meaningful shifts
            shifts[team] = round(shift, 4)

    return shifts


def get_big_movers(shifts: dict[str, float], top_n: int = 5) -> dict:
    """Return biggest gainers and losers from probability shifts."""
    if not shifts:
        return {"gainers": [], "losers": []}

    sorted_shifts = sorted(shifts.items(), key=lambda x: x[1])
    gainers = [(t, s) for t, s in sorted_shifts if s > 0][-top_n:][::-1]
    losers  = [(t, s) for t, s in sorted_shifts if s < 0][:top_n]

    return {
        "gainers": [{"team": t, "shift": s} for t, s in gainers],
        "losers":  [{"team": t, "shift": s} for t, s in losers],
    }


def format_outright_odds_table(
    results: dict,
    previous: dict | None = None,
    top_n: int = 20,
) -> str:
    """
    Format tournament winner odds as a printable table.

    Includes day-over-day change arrows if previous results provided.
    """
    win_probs   = results.get("win_probs", {})
    round_probs = results.get("round_probs", {})
    n_sims      = results.get("n_simulations", 0)

    sorted_teams = sorted(win_probs.items(), key=lambda x: -x[1])[:top_n]

    prev_probs = previous.get("win_probs", {}) if previous else {}

    lines = [
        f"\n{'═'*72}",
        f"  WC 2026 TOURNAMENT ODDS  (based on {n_sims:,} simulations)",
        f"{'═'*72}",
        f"  {'Rank':<5} {'Team':<22} {'Win%':>6}  {'Δ':>6}  {'Final':>6}  {'SF':>6}  {'QF':>6}",
        f"{'─'*72}",
    ]

    for rank, (team, win_p) in enumerate(sorted_teams, 1):
        rp        = round_probs.get(team, {})
        prev_win  = prev_probs.get(team, win_p)
        delta     = win_p - prev_win
        delta_str = f"{delta:+.1%}" if previous and abs(delta) > 0.001 else "  —  "
        arrow     = "↑" if delta > 0.005 else "↓" if delta < -0.005 else " "

        lines.append(
            f"  {rank:<5} {team:<22} {win_p:>6.1%}  "
            f"{arrow}{delta_str:>5}  "
            f"{rp.get('final', 0):>6.1%}  "
            f"{rp.get('sf', 0):>6.1%}  "
            f"{rp.get('qf', 0):>6.1%}"
        )

    lines.append(f"{'─'*72}")
    lines.append(f"  Run at: {results.get('metadata', {}).get('run_at', 'unknown')}")
    lines.append(f"{'═'*72}")
    return "\n".join(lines)


def format_finals_table(results: dict, top_n: int = 8) -> str:
    """Format most likely final matchups."""
    top_finals = results.get("top_finals", [])[:top_n]
    if not top_finals:
        return "  No finals data available."

    lines = [
        f"\n  Most Likely Final Matchups",
        f"  {'─'*40}",
    ]
    for i, f in enumerate(top_finals, 1):
        teams = " vs ".join(f["teams"])
        lines.append(f"  {i}. {teams:<32} {f['probability']:.1%}")

    return "\n".join(lines)


def format_movers_report(shifts: dict[str, float]) -> str:
    """Format probability movers since yesterday."""
    if not shifts:
        return "  No probability shifts (first simulation run)."

    movers = get_big_movers(shifts)
    lines  = [f"\n  Biggest Movers Since Yesterday", f"  {'─'*40}"]

    if movers["gainers"]:
        lines.append("  Gainers:")
        for g in movers["gainers"]:
            lines.append(f"    ↑ {g['team']:<22} {g['shift']:+.1%}")

    if movers["losers"]:
        lines.append("  Losers:")
        for l in movers["losers"]:
            lines.append(f"    ↓ {l['team']:<22} {l['shift']:+.1%}")

    return "\n".join(lines)


def format_full_odds_report(current: dict, previous: dict | None = None) -> str:
    """Combine all odds tables into a single report string."""
    shifts      = compute_probability_shifts(current, previous)
    odds_table  = format_outright_odds_table(current, previous)
    finals_table = format_finals_table(current)
    movers       = format_movers_report(shifts)
    return "\n".join([odds_table, finals_table, movers])


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    current  = load_simulation_results()
    previous = load_previous_results()

    if not current:
        print("\nNo simulation results found.")
        print("Run: python -m src.simulation.monte_carlo --n 1000")
    else:
        print(format_full_odds_report(current, previous))
