"""
reporting/daily_report.py
──────────────────────────
Generates the daily prediction report — today's match predictions
plus model health metrics and tournament odds.

Output format: human-readable console + saved JSON for logging.

Called as Step 9 of the daily pipeline (pipeline/daily_run.py).

From PLAN.md §9.
"""

import json
import logging
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

from src.reporting.performance_tracker  import (
    load_performance_log, compute_cumulative_metrics,
    format_performance_summary,
)
from src.reporting.tournament_odds      import (
    load_simulation_results, load_previous_results,
    format_outright_odds_table, format_finals_table,
    compute_probability_shifts, format_movers_report,
)
from src.models.predict                 import format_prediction_report
from src.updater.confidence_decay       import get_upset_count, apply_decay_to_prediction

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)

REPORTS_DIR = Path(config.ROOT_DIR) / "reports"


def generate_daily_report(
    todays_predictions: list[dict],
    yesterdays_results: list[dict] | None = None,
    yesterdays_classifications: list[dict] | None = None,
    matchday_label: str = "",
) -> dict:
    """
    Generate the full daily report.

    Parameters
    ----------
    todays_predictions         : list of prediction dicts for today's matches
    yesterdays_results         : completed results from yesterday
    yesterdays_classifications : upset classification dicts from yesterday
    matchday_label             : e.g. "Group Stage MD3"

    Returns
    -------
    dict with full report data. Also saves to reports/YYYY-MM-DD.json.
    """
    today = date.today().isoformat()

    # ── Count upsets seen so far in tournament ──────────────────────────────
    all_live_results = _load_all_live_results()
    upsets_seen      = get_upset_count(all_live_results)
    matches_played   = len(all_live_results)

    # ── Apply confidence decay to today's predictions ───────────────────────
    decayed_predictions = []
    for pred in todays_predictions:
        decayed = apply_decay_to_prediction(
            pred.copy(), matches_played, upsets_seen
        )
        decayed_predictions.append(decayed)

    # ── Flag predictions that shifted >10% vs yesterday ─────────────────────
    shifted = _detect_prediction_shifts(decayed_predictions)

    # ── Simulation results ───────────────────────────────────────────────────
    sim_results  = load_simulation_results()
    prev_results = load_previous_results()
    prob_shifts  = compute_probability_shifts(sim_results or {}, prev_results)

    # ── Performance metrics ──────────────────────────────────────────────────
    perf_log    = load_performance_log()
    cumulative  = compute_cumulative_metrics(perf_log)

    # ── Assemble report dict ─────────────────────────────────────────────────
    report = {
        "date":                  today,
        "matchday":              matchday_label,
        "generated_at":          datetime.now(timezone.utc).isoformat(),
        "tournament_context": {
            "matches_played":    matches_played,
            "upsets_seen":       upsets_seen,
            "upset_rate":        round(upsets_seen / max(matches_played, 1), 3),
        },
        "todays_predictions":    decayed_predictions,
        "shifted_predictions":   shifted,
        "yesterdays_results":    yesterdays_results or [],
        "yesterdays_upsets":     yesterdays_classifications or [],
        "performance":           cumulative,
        "tournament_odds":       {
            "top20": sorted(
                (sim_results or {}).get("win_probs", {}).items(),
                key=lambda x: -x[1]
            )[:20],
            "top_finals": (sim_results or {}).get("top_finals", [])[:5],
            "probability_shifts": prob_shifts,
        },
    }

    # ── Save report ──────────────────────────────────────────────────────────
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / f"{today}.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info(f"Daily report saved → {report_path}")

    return report


def print_daily_report(report: dict) -> None:
    """Print the daily report to console in a readable format."""
    today     = report.get("date", "")
    matchday  = report.get("matchday", "")
    ctx       = report.get("tournament_context", {})
    shifted   = report.get("shifted_predictions", [])
    sim       = report.get("tournament_odds", {})

    print(f"\n{'█'*72}")
    print(f"  WC 2026 DAILY PREDICTION REPORT — {today}  {matchday}")
    print(f"{'█'*72}")

    # Tournament context
    print(f"\n  Tournament Status: {ctx.get('matches_played', 0)} matches played, "
          f"{ctx.get('upsets_seen', 0)} upsets ({ctx.get('upset_rate', 0):.0%} upset rate)")

    # Yesterday's results and upsets
    if report.get("yesterdays_results"):
        print(f"\n  Yesterday's Results:")
        for r in report["yesterdays_results"]:
            print(f"    {r.get('home_team', '')} {r.get('home_score', '')}–"
                  f"{r.get('away_score', '')} {r.get('away_team', '')}")

    if report.get("yesterdays_upsets"):
        real_upsets = [u for u in report["yesterdays_upsets"] if u.get("upset_type") == "B_real"]
        if real_upsets:
            print(f"\n  ⚠ Real Upsets Detected:")
            for u in real_upsets:
                print(f"    {u.get('winner')} beat "
                      f"{u.get('away_team') if u.get('winner') == u.get('home_team') else u.get('home_team')} "
                      f"(ELO surprise: {u.get('elo_surprise', 0):.2f})")

    # Today's predictions
    preds = report.get("todays_predictions", [])
    if preds:
        print(f"\n{'─'*72}")
        print(f"  TODAY'S PREDICTIONS ({len(preds)} matches)")
        print(f"{'─'*72}")
        for pred in preds:
            print(format_prediction_report(pred))
    else:
        print("\n  No matches today.")

    # Shifted predictions alert
    if shifted:
        print(f"\n  ⚑ PREDICTION SHIFTS > 10% vs Yesterday:")
        for s in shifted:
            print(f"    {s.get('team_a')} vs {s.get('team_b')}: "
                  f"{s.get('shift_direction')} {s.get('shift_magnitude', 0):.1%}")

    # Performance summary
    perf = report.get("performance", {})
    if perf:
        print(f"\n{format_performance_summary(perf)}")

    # Tournament odds (top 10)
    top20 = sim.get("top20", [])
    if top20:
        print(f"\n  Tournament Winner Odds (Top 10):")
        print(f"  {'─'*40}")
        shifts = sim.get("probability_shifts", {})
        for team, prob in top20[:10]:
            shift = shifts.get(team, 0)
            arrow = "↑" if shift > 0.005 else "↓" if shift < -0.005 else " "
            shift_str = f"{shift:+.1%}" if abs(shift) > 0.001 else "   "
            print(f"    {arrow} {team:<22} {prob:.1%}  {shift_str}")

    # Most likely finals
    top_finals = sim.get("top_finals", [])
    if top_finals:
        print(f"\n  Most Likely Final:")
        f = top_finals[0]
        print(f"    {' vs '.join(f['teams'])} ({f['probability']:.1%})")

    print(f"\n{'█'*72}\n")


def _load_all_live_results() -> list[dict]:
    """Load all WC 2026 live results from the accumulation CSV."""
    path = Path(config.PROCESSED_DIR) / "wc_2026_results_live.csv"
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict("records")
    except Exception:
        return []


def _detect_prediction_shifts(
    todays_preds: list[dict],
    threshold: float = 0.10,
) -> list[dict]:
    """
    Detect predictions that shifted > threshold vs yesterday's report.

    Loads yesterday's report JSON if available.
    """
    yesterday = (date.today() - pd.Timedelta(days=1)).isoformat()
    prev_report_path = REPORTS_DIR / f"{yesterday}.json"

    if not prev_report_path.exists():
        return []

    try:
        prev_report = json.loads(prev_report_path.read_text()) if prev_report_path.stat().st_size > 0 else {}
        prev_preds  = {
            f"{p['team_a']}|{p['team_b']}": p
            for p in prev_report.get("todays_predictions", [])
        }
    except Exception:
        return []

    shifted = []
    for pred in todays_preds:
        key  = f"{pred.get('team_a')}|{pred.get('team_b')}"
        prev = prev_preds.get(key)
        if not prev:
            continue

        curr_home = pred.get("prob_home_win", 0.33)
        prev_home = prev.get("prob_home_win", 0.33)
        magnitude = abs(curr_home - prev_home)

        if magnitude >= threshold:
            shifted.append({
                "team_a":          pred.get("team_a"),
                "team_b":          pred.get("team_b"),
                "shift_direction": "↑" if curr_home > prev_home else "↓",
                "shift_magnitude": magnitude,
                "prev_prob_home":  prev_home,
                "curr_prob_home":  curr_home,
            })

    return shifted


# ── CLI entry point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Show whatever is in the most recent report, or generate a blank one
    today         = date.today().isoformat()
    report_path   = REPORTS_DIR / f"{today}.json"

    if report_path.exists() and report_path.stat().st_size > 0:
        report = json.loads(report_path.read_text())
        print_daily_report(report)
    else:
        print(f"\nNo report found for {today}.")
        print("Run pipeline/daily_run.py to generate today's report.")

        # Show if any simulation results are available
        sim = load_simulation_results()
        if sim:
            print(format_outright_odds_table(sim, top_n=10))
