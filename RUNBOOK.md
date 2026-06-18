# WC 2026 Predictor — Runbook
## Everything you need to run and maintain the system

---

## Table of Contents

1. [One-Time Setup](#1-one-time-setup)
2. [Daily Routine](#2-daily-routine)
3. [Matchday Labels Reference](#3-matchday-labels-reference)
4. [Useful Commands](#4-useful-commands)
5. [Weekly Maintenance](#5-weekly-maintenance)
6. [Monitoring Model Health](#6-monitoring-model-health)
7. [Troubleshooting](#7-troubleshooting)
8. [What the Daily Report Looks Like](#8-what-the-daily-report-looks-like)
9. [Quick Reference Card](#9-quick-reference-card)

---

## 1. One-Time Setup

Run these commands **once before your first predictions**. Order matters.

### Step 1 — Add your API keys

Open `config.py` and fill in your three API keys:

```python
FOOTBALL_DATA_ORG_KEY = "your_key_here"   # football-data.org
API_FOOTBALL_KEY      = "your_key_here"   # api-football.com (RapidAPI)
ODDSPAPI_KEY          = "your_key_here"   # oddspapi.io
```

**Where to get them (all free):**
- football-data.org → https://www.football-data.org/client/register
- API-Football → https://www.api-football.com/ (sign up via RapidAPI)
- OddsPapi → https://oddspapi.io/

---

### Step 2 — Scrape ELO seed values

```bash
python3 -m src.data.fetch_elo_seed
```

Scrapes current international ELO ratings from eloratings.net. Takes ~10 seconds. No API key needed.

**Why it matters:** Without this, every ELO feature defaults to 1750 (neutral prior) and predictions are significantly worse.

---

### Step 3 — Run pretournament setup

```bash
python3 -m pipeline.pretournament_setup --skip-squads --skip-xg
```

This pulls WC 2026 fixtures, group assignments, and initialises the ELO state file. Uses your football-data.org key.

---

### Step 4 — Pull squad data

```bash
python3 -m src.data.fetch_squads
```

Pulls all 48 WC squad lists from API-Football (~15 requests, well within the 100/day free limit). Enables squad strength features (top-5 league %, avg club tier).

---

### Step 5 — Pull historical WC xG data

```bash
python3 -m src.data.fetch_xg --historical
```

Downloads WC 2018 and 2022 event-level xG from StatsBomb Open Data (free, no key needed). Takes 5–10 minutes. Used by the upset classifier to distinguish real upsets from lucky ones.

---

### Step 6 — Train the models

```bash
python3 -m src.models.train --qualifiers --start-year 2006 --end-year 2021
python3 -m src.models.ensemble
python3 -m src.models.calibrate
```

Trains RandomForest, XGBoost, and Logistic Regression on historical WC and qualifier data (2006–2021), builds the stacking meta-learner, then applies Platt scaling calibration.

**Time:** 5–15 minutes depending on your machine.

`--qualifiers` adds WC qualifier matches (UEFA Nations League, Copa América, etc.) giving ~5,000 training rows vs ~200 WC-only. Always use it.

---

### Step 7 — Validate on WC 2022

```bash
python3 -m pipeline.backfill --year 2022
```

Tests the trained models on WC 2022 (never seen during training). Check the output:
- Accuracy should be **~52–54%**
- Log-loss should be **< 1.1**

If numbers look reasonable, you're ready to predict.

---

### Step 8 — Pull today's odds (optional but recommended)

```bash
python3 -m src.data.fetch_odds
```

Fetches today's WC match odds from OddsPapi (includes Pinnacle — the sharpest bookmaker). Adds implied probability features and enables the market disagreement score.

---

### Setup is complete ✓

You only need to run steps 1–7 once. From here on, the [daily routine](#2-daily-routine) handles everything automatically.

---

## 2. Daily Routine

**Run once per morning** — before you check the scores so overnight results feed in fresh.

```bash
python3 -m pipeline.daily_run --matchday "Group Stage MD1"
```

Change the `--matchday` label to match where you are in the tournament (see [Section 3](#3-matchday-labels-reference)). The label is just for the report heading — it doesn't affect the logic.

### What it does automatically

| Step | What happens |
|---|---|
| 1 | Pulls last night's results from football-data.org |
| 2 | Classifies each result → expected / real upset / lucky upset (uses xG) |
| 3 | Updates ELO ratings for all teams that played |
| 4 | Updates Bayesian team strength beliefs |
| 5 | Updates group standings and qualification flags, refits calibration layer |
| 6 | Re-runs 10,000 Monte Carlo tournament simulations |
| 7 | Generates predictions for today's matches |
| 8 | Flags any prediction that shifted > 10pp vs yesterday |
| 9 | Prints the full daily report |

**Everything is automatic.** You never manually update ELO, recalibrate, or re-run simulations — `daily_run` handles all of it.

### On days with no matches

Rest days (common between knockout rounds) are fine — the pipeline detects no new results and no fixtures and skips gracefully. You can skip running it on rest days if you want.

### Faster run (skip Monte Carlo)

If you're in a hurry and just want today's predictions without the 10,000 simulations (~3–5 min):

```bash
python3 -m pipeline.daily_run --matchday "Quarter Finals" --skip-sim
```

`--skip-sim` uses yesterday's simulation results for tournament odds while predictions for today's matches are still fully fresh.

---

## 3. Matchday Labels Reference

Use these as your `--matchday` argument. Copy and paste directly.

### Group Stage (June 11 – July 2)

```bash
python3 -m pipeline.daily_run --matchday "Group Stage MD1"
python3 -m pipeline.daily_run --matchday "Group Stage MD2"
python3 -m pipeline.daily_run --matchday "Group Stage MD3"
```

### Knockout Rounds

```bash
python3 -m pipeline.daily_run --matchday "Round of 32"
python3 -m pipeline.daily_run --matchday "Round of 16"
python3 -m pipeline.daily_run --matchday "Quarter Finals"
python3 -m pipeline.daily_run --matchday "Semi Finals"
python3 -m pipeline.daily_run --matchday "Third Place"
python3 -m pipeline.daily_run --matchday "Final"
```

---

## 4. Useful Commands

### Re-read today's report without re-running everything

```bash
python3 -m src.reporting.daily_report
```

### Check tournament winner odds standalone

```bash
python3 -m src.reporting.tournament_odds
```

### Predict a specific match manually

```bash
python3 -m src.models.predict --match "France" "England" "2026-07-04" "QUARTER_FINAL"
```

Format: `--match "Team A" "Team B" "YYYY-MM-DD" "STAGE"`

Valid stage values: `GROUP_STAGE`, `ROUND_OF_32`, `ROUND_OF_16`, `QUARTER_FINAL`, `SEMI_FINAL`, `FINAL`

### Run Monte Carlo simulation standalone

```bash
# Quick test (500 simulations)
python3 -m src.simulation.monte_carlo --n 500

# Full production run (10,000 simulations)
python3 -m src.simulation.monte_carlo --n 10000
```

### Check current ELO ratings

```bash
python3 -m src.features.elo_features
```

### Check group standings

```bash
python3 -m src.updater.group_tracker
```

### Refresh today's odds (run before daily_run for freshest data)

```bash
python3 -m src.data.fetch_odds
```

### Force-refresh fixtures (if results aren't showing up)

```bash
python3 -m src.data.fetch_fixtures --force --results
```

### Dry run — test the pipeline without writing anything to disk

```bash
python3 -m pipeline.daily_run --matchday "Group Stage MD1" --dry-run
```

Useful for debugging without touching your live ELO state or calibration files.

---

## 5. Weekly Maintenance

### Refresh squad data (once per week)

```bash
python3 -m src.data.fetch_squads --force
```

Costs ~15 of your 100 daily API-Football requests. Do this once a week, or immediately after a major squad news event (star player injury, suspension).

**Don't run it every day** — it uses too many API credits.

### Re-scrape ELO seeds (optional)

The ELO seeds are only used to initialise state before the tournament. Once `daily_run` has been running, your `elo_state.json` file is being updated from actual WC results, so the seeds no longer matter. No need to re-scrape.

---

## 6. Monitoring Model Health

The daily report prints a performance summary automatically. To check it explicitly at any time:

```bash
python3 -m src.reporting.performance_tracker
```

### What to watch

| Metric | Healthy | Warning |
|---|---|---|
| Log-loss | Decreasing over time | Increasing — recalibrator may be overreacting |
| Accuracy | ~52–54% | Below 45% — check for data issues |
| vs Bookmaker | Positive or near zero | Deeply negative — model has systematic bias |
| Log-loss trend | `improving` or `stable` | `declining` |

### Backfill against any year for a sanity check

```bash
python3 -m pipeline.backfill --year 2022
python3 -m pipeline.backfill --year 2018
```

---

## 7. Troubleshooting

### "No fixture data available"

Your football-data.org API key isn't set or the request failed.

```bash
# Check your key is set
python3 -c "import config as c; print(repr(c.FOOTBALL_DATA_ORG_KEY))"

# Force re-fetch fixtures
python3 -m src.data.fetch_fixtures --force
```

### "Models not found"

You need to train the models (Step 6 of setup).

```bash
python3 -m src.models.train --qualifiers
python3 -m src.models.ensemble
python3 -m src.models.calibrate
```

### "ELO state not loaded — returning empty dict"

The ELO seed file is missing. Run:

```bash
python3 -m src.data.fetch_elo_seed
python3 -m pipeline.pretournament_setup --skip-squads --skip-xg
```

### "No odds in cache"

Either the OddsPapi key isn't set, or no odds have been fetched yet for today.

```bash
python3 -m src.data.fetch_odds
```

If no odds are available, predictions still run — they just use neutral 33/33/33 priors for the odds features.

### Predictions look wrong / not updating

Check if the live results CSV is being populated:

```bash
python3 -c "
import pandas as pd
df = pd.read_csv('data/processed/wc_2026_results_live.csv')
print(f'{len(df)} results recorded')
print(df.tail(5)[['date','home_team','away_team','home_score','away_score']])
"
```

If it's empty or stale, force a fixture refresh:

```bash
python3 -m src.data.fetch_fixtures --force --results
```

### API rate limit hit (football-data.org)

The free tier is 10 req/min. The code automatically sleeps between requests. If you see a 429 error, wait 60 seconds and try again.

### API credit running low (API-Football — 100/day)

Check how many credits you've used. The daily pipeline uses roughly:
- Match stats/xG for yesterday's matches: ~8 req
- Lineups for today's matches: ~4 req
- Buffer remaining: ~88

If you're close to the limit, pass `--skip-sim` and avoid running `fetch_squads` that day.

### Running the full test suite

If something breaks and you want to verify the codebase is intact:

```bash
pytest tests/ -v
```

All 101 tests should pass in ~10 seconds. No API keys required for tests.

---

## 8. What the Daily Report Looks Like

```
████████████████████████████████████████████████████████████████████████
  WC 2026 DAILY PREDICTION REPORT — 2026-07-04  Quarter Finals
████████████████████████████████████████████████████████████████████████

  Tournament Status: 52 matches played, 8 upsets (15% upset rate)

  Yesterday's Results:
    Brazil 2–1 Uruguay
    France 1–0 Spain

  ⚠ Real Upsets Detected:
    Spain beat Germany (ELO surprise: 0.51)

  ────────────────────────────────────────────────────────────────────
  TODAY'S PREDICTIONS (2 matches)
  ────────────────────────────────────────────────────────────────────

  France               vs  England
  2026-07-04  [QUARTER_FINAL]

  France WIN          58%
  DRAW                21%
  England WIN         21%

  Prediction: France WIN  [MED]

  ────────────────────────────────────────────────────────────────────

  Brazil               vs  Argentina
  2026-07-04  [QUARTER_FINAL]

  Brazil WIN          45%
  DRAW                22%
  Argentina WIN       33%

  Prediction: Brazil WIN  [LOW]  ⚑ shifted 12% vs yesterday

  ────────────────────────────────────────────────────────────────────
  Model Performance Summary
  ────────────────────────────────────────────────────────────────────
  Matchdays tracked  : 12
  Total matches      : 52
  Avg accuracy       : 0.531
  Avg log-loss       : 0.981
  vs Bookmaker       : +0.014 (beating bookmaker)
  Log-loss trend     : improving

  Tournament Winner Odds (Top 10):
  ────────────────────────────────────────────────────────────────────
  ↑ France                22.3%  +2.1%
  ↓ Brazil                19.8%  -1.4%
    Argentina             17.2%
    England               11.4%
    Spain                  8.3%  ↓ -3.2%
    Morocco                6.1%
    Germany                5.4%
    Netherlands            4.8%
    Portugal               4.2%
    United States          2.9%

  Most Likely Final:
    France vs Brazil (8.4%)
████████████████████████████████████████████████████████████████████████
```

### Reading the confidence tiers

| Tier | Meaning | What to do |
|---|---|---|
| `HIGH` | Model is confident (>65% for top outcome) | Trust it |
| `MED` | Reasonably confident (50–65%) | Good signal, some uncertainty |
| `LOW` | Low confidence (40–50%) | Close match, take with caution |
| `TOSS` | Essentially a coin flip (<40%) | Any result is plausible |

### Reading the ⚑ shift flag

A prediction marked `⚑ shifted 12% vs yesterday` means the model's home win probability moved by more than 10 percentage points since yesterday's run. Usually caused by:
- A key player injury announced overnight
- ELO update after an unexpected result
- Odds market moving significantly

These are worth paying attention to.

---

## 9. Quick Reference Card

```
─────────────────────────────────────────────────────────────────
  DAILY (every morning)
─────────────────────────────────────────────────────────────────
  python3 -m pipeline.daily_run --matchday "Group Stage MD2"

  Faster (no simulation):
  python3 -m pipeline.daily_run --matchday "QF" --skip-sim

─────────────────────────────────────────────────────────────────
  ANYTIME
─────────────────────────────────────────────────────────────────
  Re-read today's report:
  python3 -m src.reporting.daily_report

  Tournament winner odds:
  python3 -m src.reporting.tournament_odds

  Predict one match:
  python3 -m src.models.predict --match "Brazil" "France" "2026-07-05" "QUARTER_FINAL"

  Check model health:
  python3 -m src.reporting.performance_tracker

─────────────────────────────────────────────────────────────────
  WEEKLY
─────────────────────────────────────────────────────────────────
  Refresh squad data:
  python3 -m src.data.fetch_squads --force

─────────────────────────────────────────────────────────────────
  IF SOMETHING BREAKS
─────────────────────────────────────────────────────────────────
  Run tests:           pytest tests/ -v
  Force fixtures:      python3 -m src.data.fetch_fixtures --force --results
  Retrain models:      python3 -m src.models.train --qualifiers
                       python3 -m src.models.ensemble
                       python3 -m src.models.calibrate
  Dry run (safe):      python3 -m pipeline.daily_run --dry-run --skip-sim
─────────────────────────────────────────────────────────────────
```

---

*Read `README.md` for project overview and setup. Read `ARCHITECTURE.md` for technical decisions.*
*WC 2026: June 11 – July 19, 2026 | USA, Canada, Mexico*
