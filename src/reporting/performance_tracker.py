"""
reporting/performance_tracker.py
──────────────────────────────────
Tracks model performance metrics across the tournament.

Metrics tracked after each matchday:
  log_loss       : primary calibration quality (should decrease over time)
  brier_score    : probability calibration
  accuracy       : raw correctness
  vs_bookmaker   : our log-loss vs bookmaker implied log-loss
  upset_detection: did we flag upsets before they happened?

State file: data/processed/performance_log.json
  Append-only log: one entry per matchday.

From PLAN.md §5.5.
"""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logger = logging.getLogger(__name__)

PERFORMANCE_LOG_PATH = Path(config.PROCESSED_DIR) / "performance_log.json"


def load_performance_log() -> list[dict]:
    """Load all performance log entries."""
    if not PERFORMANCE_LOG_PATH.exists() or PERFORMANCE_LOG_PATH.stat().st_size == 0:
        return []
    return json.loads(PERFORMANCE_LOG_PATH.read_text())


def save_performance_log(log: list[dict]) -> None:
    PERFORMANCE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    PERFORMANCE_LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False))


def compute_log_loss(y_true: list[int], y_proba: list[list[float]]) -> float:
    """Compute multiclass log-loss. y_true in {0,1,2}."""
    eps = 1e-10
    ll  = 0.0
    for true, probs in zip(y_true, y_proba):
        ll -= np.log(max(probs[true], eps))
    return round(ll / max(len(y_true), 1), 4)


def compute_brier_score(y_true: list[int], y_proba: list[list[float]], cls: int = 0) -> float:
    """Brier score for a specific class (default: home_win = class 0)."""
    scores = [(int(t == cls) - p[cls]) ** 2 for t, p in zip(y_true, y_proba)]
    return round(np.mean(scores), 4) if scores else 0.0


def compute_accuracy(y_true: list[int], y_pred: list[int]) -> float:
    if not y_true:
        return 0.0
    return round(sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true), 4)


def _encode_outcome(home_score: float, away_score: float) -> int:
    """Encode match outcome as int: 0=home_win, 1=draw, 2=away_win."""
    if home_score > away_score:
        return 0
    elif home_score == away_score:
        return 1
    else:
        return 2


def record_matchday_performance(
    predictions: list[dict],
    results: list[dict],
    matchday_label: str = "",
) -> dict:
    """
    Compute and record performance metrics for a completed matchday.

    Parameters
    ----------
    predictions   : list of prediction dicts from predict_match()
                    must contain prob_home_win, prob_draw, prob_away_win
    results       : list of actual result dicts (home_score, away_score)
    matchday_label: human-readable label (e.g. "Group Stage MD1")

    Returns
    -------
    dict of metrics for this matchday. Also appended to performance log.
    """
    # Match predictions to results by team pair
    paired = _pair_predictions_to_results(predictions, results)
    if not paired:
        logger.warning("No matched prediction-result pairs found")
        return {}

    y_true   = [p["outcome"] for p in paired]
    y_proba  = [[p["prob_home_win"], p["prob_draw"], p["prob_away_win"]] for p in paired]
    y_pred   = [int(np.argmax(p)) for p in y_proba]

    our_ll   = compute_log_loss(y_true, y_proba)
    brier    = compute_brier_score(y_true, y_proba)
    acc      = compute_accuracy(y_true, y_pred)

    # Bookmaker log-loss (using implied probabilities as "their predictions")
    book_ll  = _compute_bookmaker_log_loss(paired, y_true)

    # Upset detection: did we give low confidence to matches that were upsets?
    upset_detection = _compute_upset_detection(paired)

    metrics = {
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "matchday":         matchday_label,
        "n_matches":        len(paired),
        "log_loss":         our_ll,
        "brier_score":      brier,
        "accuracy":         acc,
        "bookmaker_log_loss": book_ll,
        "vs_bookmaker":     round(book_ll - our_ll, 4),  # positive = we beat bookmaker
        "upset_detection":  upset_detection,
        "cumulative":       False,  # marked True when computed over full tournament
    }

    # Append to log
    log = load_performance_log()
    log.append(metrics)
    save_performance_log(log)

    logger.info(
        f"Performance [{matchday_label}]: "
        f"acc={acc:.3f}  ll={our_ll:.3f}  brier={brier:.3f}  "
        f"vs_book={metrics['vs_bookmaker']:+.3f}"
    )
    return metrics


def compute_cumulative_metrics(log: list[dict] | None = None) -> dict:
    """
    Compute cumulative metrics across all recorded matchdays.

    Returns summary dict suitable for daily_report.py.
    """
    if log is None:
        log = load_performance_log()

    if not log:
        return {}

    # Filter to matchday entries (not cumulative summaries)
    matchday_entries = [e for e in log if not e.get("cumulative")]

    if not matchday_entries:
        return {}

    def avg(key):
        vals = [e[key] for e in matchday_entries if key in e and e[key] is not None]
        return round(np.mean(vals), 4) if vals else None

    cumulative = {
        "timestamp":          datetime.now(timezone.utc).isoformat(),
        "total_matchdays":    len(matchday_entries),
        "total_matches":      sum(e.get("n_matches", 0) for e in matchday_entries),
        "avg_log_loss":       avg("log_loss"),
        "avg_brier_score":    avg("brier_score"),
        "avg_accuracy":       avg("accuracy"),
        "avg_vs_bookmaker":   avg("vs_bookmaker"),
        "log_loss_trend":     _compute_trend([e.get("log_loss") for e in matchday_entries]),
        "accuracy_trend":     _compute_trend([e.get("accuracy") for e in matchday_entries]),
        "cumulative":         True,
    }

    return cumulative


def _compute_trend(values: list[float | None]) -> str:
    """Return 'improving', 'stable', or 'declining' based on recent trend."""
    clean = [v for v in values if v is not None]
    if len(clean) < 3:
        return "insufficient_data"
    recent_avg   = np.mean(clean[-3:])
    earlier_avg  = np.mean(clean[:-3]) if len(clean) > 3 else clean[0]
    diff = recent_avg - earlier_avg
    if abs(diff) < 0.01:
        return "stable"
    return "improving" if diff < 0 else "declining"  # lower log-loss = better


def _pair_predictions_to_results(
    predictions: list[dict],
    results: list[dict],
) -> list[dict]:
    """Match prediction dicts to result dicts by team names."""
    paired = []
    results_lookup = {}
    for r in results:
        key = f"{r.get('home_team', '')}|{r.get('away_team', '')}"
        results_lookup[key] = r

    for pred in predictions:
        team_a = pred.get("team_a", "")
        team_b = pred.get("team_b", "")
        key = f"{team_a}|{team_b}"
        result = results_lookup.get(key)
        if not result:
            continue

        hs = result.get("home_score")
        as_ = result.get("away_score")
        if hs is None or as_ is None:
            continue

        paired.append({
            **pred,
            "outcome":    _encode_outcome(float(hs), float(as_)),
            "home_score": hs,
            "away_score": as_,
        })

    return paired


def _compute_bookmaker_log_loss(paired: list[dict], y_true: list[int]) -> float | None:
    """Compute bookmaker log-loss using their implied probabilities."""
    if not any(p.get("implied_prob_a") for p in paired):
        return None

    eps  = 1e-10
    ll   = 0.0
    n    = 0

    for true, pred in zip(y_true, paired):
        ph = pred.get("implied_prob_a")
        pd_ = pred.get("implied_prob_draw")
        pa  = pred.get("implied_prob_b")
        if ph is None or pd_ is None or pa is None:
            continue

        book_probs = [ph, pd_, pa]
        ll        -= np.log(max(book_probs[true], eps))
        n         += 1

    return round(ll / n, 4) if n > 0 else None


def _compute_upset_detection(paired: list[dict]) -> dict:
    """
    Measure how well we flagged upsets before they happened.

    An upset is "detected" if our model gave it LOW/TOSS confidence
    AND it turned out to be an upset.
    """
    n_upsets      = 0
    n_flagged     = 0
    n_detected    = 0

    for p in paired:
        outcome     = p.get("outcome")
        pred_idx    = int(np.argmax([
            p.get("prob_home_win", 0.33),
            p.get("prob_draw", 0.33),
            p.get("prob_away_win", 0.33),
        ]))
        is_upset    = (outcome != pred_idx)  # simplified: result != prediction
        tier        = p.get("confidence_tier", "MED")
        low_conf    = tier in ("LOW", "TOSS")

        if is_upset:
            n_upsets += 1
            if low_conf:
                n_detected += 1

        if low_conf:
            n_flagged += 1

    return {
        "n_upsets":       n_upsets,
        "n_flagged":      n_flagged,
        "n_detected":     n_detected,
        "detection_rate": round(n_detected / max(n_upsets, 1), 3),
        "false_alarm_rate": round(
            (n_flagged - n_detected) / max(len(paired), 1), 3
        ),
    }


def format_performance_summary(cumulative: dict) -> str:
    """Format cumulative metrics as a readable summary string."""
    if not cumulative:
        return "No performance data yet."

    vs_book = cumulative.get("avg_vs_bookmaker")
    vs_book_str = (
        f"{vs_book:+.4f} ({'beating' if vs_book > 0 else 'losing to'} bookmaker)"
        if vs_book is not None else "N/A"
    )

    return "\n".join([
        f"{'─'*50}",
        f"  Model Performance Summary",
        f"{'─'*50}",
        f"  Matchdays tracked  : {cumulative.get('total_matchdays', 0)}",
        f"  Total matches      : {cumulative.get('total_matches', 0)}",
        f"  Avg accuracy       : {cumulative.get('avg_accuracy', 0):.3f}",
        f"  Avg log-loss       : {cumulative.get('avg_log_loss', 0):.3f}",
        f"  Avg Brier score    : {cumulative.get('avg_brier_score', 0):.3f}",
        f"  vs Bookmaker       : {vs_book_str}",
        f"  Log-loss trend     : {cumulative.get('log_loss_trend', 'N/A')}",
        f"  Accuracy trend     : {cumulative.get('accuracy_trend', 'N/A')}",
        f"{'─'*50}",
    ])


# ── CLI sanity check ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    log = load_performance_log()
    print(f"\nPerformance log: {len(log)} entries\n")

    if not log:
        print("  No performance data yet — this fills in during the tournament")
        print("  Called automatically by pipeline/daily_run.py after each matchday")
    else:
        cumulative = compute_cumulative_metrics(log)
        print(format_performance_summary(cumulative))
