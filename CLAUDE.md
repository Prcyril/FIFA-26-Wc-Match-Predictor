# CLAUDE.md — WC 2026 Predictor
## Context for Claude Code debugging sessions

This file gives Claude Code everything it needs to debug, extend, and maintain this project without needing to read the full conversation history. Read this file first before touching any code.

---

## What This Project Is

A machine learning system that predicts FIFA World Cup 2026 match outcomes and simulates the full tournament bracket. Built for personal use and a small circle of friends.

**Three active goals:**
1. Predict match outcomes (W/D/L) with calibrated probabilities for every WC match
2. Run 10,000 Monte Carlo tournament simulations to produce winner odds and round-by-round survival probabilities
3. Recalibrate automatically after each matchday so the model improves as results come in

**Origin:** Adapted from a Premier League predictor codebase (by Mariana Antaya on GitHub). The PL model's structure is reused but all features, data sources, and update logic are rebuilt for international football.

**Tournament:** June 11 – July 19, 2026 | 48 teams | 104 matches | USA, Canada, Mexico

---

## Tech Stack

- **Language:** Python 3.10+
- **ML:** scikit-learn, XGBoost, LightGBM — no heavy frameworks, plain sklearn/pandas throughout
- **Data:** pandas, numpy, pyarrow (parquet)
- **APIs:** football-data.org, API-Football (RapidAPI), OddsPapi, StatsBomb Open Data, martj42 GitHub CSV, eloratings.net
- **Config:** all settings in `config.py` — API keys, feature flags, model hyperparameters, rate limits. `config_template.py` is the blank committed template; `config.py` is gitignored and is where real keys live.
- **Tests:** pytest — 101 tests, run with `pytest tests/ -v`

---

## Project Structure

```
wc_predictor/
├── config_template.py          ← ALL config lives here (API keys, settings, weights)
├── RUNBOOK.md                  ← How to run the system day-to-day
├── PLAN.md                     ← Full project plan and rationale
├── ARCHITECTURE.md             ← Every technical decision with rationale
│
├── src/
│   ├── data/                   ← Data fetchers (one file per source)
│   ├── features/               ← Feature engineering (one file per feature group)
│   ├── models/                 ← Training, stacking, calibration, prediction
│   ├── updater/                ← Daily live updating (ELO, Bayesian, recalibration)
│   ├── simulation/             ← Monte Carlo + bracket + upset classifier
│   └── reporting/              ← Daily report, tournament odds, performance tracker
│
├── pipeline/
│   ├── pretournament_setup.py  ← One-time setup (run once before tournament)
│   ├── daily_run.py            ← Main daily orchestrator (9 steps, run each morning)
│   └── backfill.py             ← Historical validation on WC 2022/2018
│
├── data/
│   ├── raw/                    ← Downloaded datasets (gitignored except venue_metadata.json)
│   ├── processed/              ← Live state files updated daily (gitignored)
│   └── cache/                  ← API response caches (gitignored)
│
├── models/
│   ├── group_stage/            ← RF, XGBoost, LR, meta-learner, calibrator
│   ├── knockout/               ← Same, separate models for knockout stage
│   ├── shootout/               ← Penalty shootout sub-model
│   └── snapshots/              ← Daily calibrator snapshots for rollback
│
├── notebooks/                  ← Jupyter notebooks 01-05 (exploration + analysis)
└── tests/                      ← pytest test suite
```

---

## Data Sources & What Each Provides

| Source | File | What it provides | Auth |
|---|---|---|---|
| martj42 GitHub | `data/raw/international_results.csv` | 49k+ international results since 1872 — form, H2H, historical WC | None |
| martj42 GitHub | `data/raw/shootout_results.csv` | All penalty shootout records | None |
| StatsBomb Open Data | `data/cache/statsbomb_wc_xg.parquet` | WC 2018+2022 event-level xG per match | None (via statsbombpy) |
| eloratings.net | `data/raw/elo_seed_values.csv` | International ELO seed values (scraped once) | None |
| football-data.org | `data/raw/wc_2026_fixtures.json` | WC 2026 fixture schedule, results, group standings | Free key |
| API-Football | `data/raw/wc_2026_squads.json` | 48 squad lists, player club data, appearances | Free key (100/day) |
| OddsPapi | `data/cache/odds_cache.json` | Bookmaker odds incl. Pinnacle (timestamped cache) | Free key |
| Static | `data/raw/venue_metadata.json` | 16 WC stadiums: lat/lon, altitude, climate zone | None (committed to repo) |

**Key data constraint:** API-Football has 100 requests/day free tier. Budget: ~8 for match stats, ~4 for lineups, ~15 for weekly squad refresh. Don't call it in loops.

---

## Live State Files (updated daily by `daily_run.py`)

These live in `data/processed/` and are the source of truth during the tournament:

| File | What it contains | Updated by |
|---|---|---|
| `elo_state.json` | Current ELO rating for each team | `src/updater/elo.py` after each match |
| `team_beliefs.json` | Bayesian belief distribution (mu, sigma) per team | `src/updater/bayesian_updater.py` |
| `group_standings.json` | Live group table, points, GD, qualification flags | `src/updater/group_tracker.py` |
| `wc_2026_results_live.csv` | Accumulates all completed WC 2026 results | `src/data/fetch_fixtures.py` |
| `features_live.parquet` | Feature matrix rebuilt for today's fixtures | `src/features/feature_pipeline.py` |

**If these are missing or corrupt**, re-run `python -m pipeline.pretournament_setup` to reinitialise.

---

## Model Architecture

### Ensemble Stack
```
Input: 139 numeric features per match
         ↓
Level 0 — Base Models (trained on WC 2006-2021 + qualifiers):
  RandomForest (base_rf.pkl)
  XGBoost      (base_xgb.pkl)
  LogisticReg  (base_lr.pkl)
         ↓ out-of-fold probability predictions (9 values: 3 models × 3 classes)
Level 1 — Meta-Learner (meta_learner.pkl):
  LogisticRegression on stacked OOF probabilities
         ↓
Calibration Layer (calibrator.pkl):
  Platt scaling (one per class: home_win, draw, away_win)
  ← THIS IS THE ONLY LAYER REFITTED DAILY DURING THE TOURNAMENT
         ↓
Output: P(home_win), P(draw), P(away_win) + confidence tier (HIGH/MED/LOW/TOSS)
```

### Two Separate Models
- `models/group_stage/` — trained on group stage data (~25% draw rate)
- `models/knockout/` — trained on knockout data (~20% draw rate, different incentives)

The correct model is selected automatically based on the `stage_knockout` feature flag.

### Shootout Sub-Model
- `models/shootout/shootout_model.pkl` — dict of team → {win_rate, experience}
- Used by Monte Carlo when a QF/SF/Final draw is sampled → determines penalty winner
- Bayesian shrinkage toward 0.5 prior (teams with no shootout history = 50/50)

---

## Feature Set (139 features total)

All features are numeric. No NaNs — neutral priors fill missing values.

### Feature Groups

| Group | Features | Source module |
|---|---|---|
| **Form** (`form_*`) | Rolling points avg (last 10, weighted), goals scored/conceded avg, win/draw/loss rate, clean sheet rate, form trend (last 5 vs last 10), time-decayed form | `src/features/form_features.py` |
| **H2H** (`h2h_*`) | Win rate all-time, win rate last 10yr, goal diff avg, competitive record, last meeting result, recent dominance (last 5), streak | `src/features/h2h_features.py` |
| **ELO** (`elo_*`) | Team A/B ELO, ELO diff, ELO win probability, ELO momentum (6mo), ELO tier | `src/features/elo_features.py` |
| **Squad** (`top5_*`, `avg_club_tier_*`, `squad_*`) | Top-5 league %, avg club tier, squad size, squad depth (appearances), quality score | `src/features/squad_features.py` |
| **Tournament** (`stage_*`, `qualified_*`, `must_win_*`, etc.) | Stage one-hot encoding, group game number, qualification flags, elimination pressure, dead rubber flag | `src/features/tournament_features.py` |
| **Venue** (`host_nation_*`, `altitude_*`, `travel_*`, etc.) | Host nation flag, altitude flag (Mexico City), continent advantage, days rest, travel distance, climate match | `src/features/venue_features.py` |
| **Odds** (`implied_prob_*`, `pinnacle_*`, etc.) | Vig-adjusted implied probs, Pinnacle-specific probs, market confidence, market disagreement score | `src/features/odds_features.py` |
| **Confederation** (`confed_*`, `historical_wc_*`, `shootout_*`, etc.) | One-hot confederation (6 categories), WC history avg round, attacking/defensive style index, shootout win rate | `src/features/confederation_features.py` |

**Key design rule:** Features are computed using only data available BEFORE the match date. The `build_match_features()` function takes a `before_date` argument that enforces this — no leakage.

---

## Daily Update System (How the Model Learns)

Runs as `pipeline/daily_run.py` — 9 steps in order:

1. **Pull results** — football-data.org → `wc_2026_results_live.csv`
2. **Classify results** — `src/simulation/upset_classifier.py` → expected / lucky upset / real upset
3. **ELO update** — `src/updater/elo.py` — upset K-multiplier (1.5×) applied to surprising results
4. **Bayesian update** — `src/updater/bayesian_updater.py` — team belief distributions (mu, sigma)
5. **Group tracker + recalibrate** — `src/updater/group_tracker.py` + `src/updater/recalibrator.py`
6. **Monte Carlo** — `src/simulation/monte_carlo.py` — 10,000 simulations with updated ELO
7. **Predict today** — `src/models/predict.py` — today's fixtures with updated features
8. **Shift detection** — flags predictions that changed > 10pp vs yesterday
9. **Report** — `src/reporting/daily_report.py`

### Critical calibration rule
Only the **calibration layer** (`calibrator.pkl`) is refitted during the tournament. The base models and meta-learner stay frozen. Retraining the full ensemble on 8–24 WC matches would overfit catastrophically.

**Recalibration weight schedule:**
- < 8 matches played: weight = 0.1 (trust pre-tournament model)
- 8–24 matches: weight = 0.3 (blend)
- 24+ matches (knockout): weight = 0.6 (trust in-tournament data more)

### Upset classification
Two types — different model responses:
- **Type A (lucky):** Favourite dominated xG but lost. → Small ELO update, don't overreact
- **Type B (real):** Underdog actually outplayed the favourite on xG. → Hard ELO update (1.5× K-factor)

xG threshold: 0.3 margin to classify xG as supporting the result.

---

## Config Reference (`config_template.py`)

All tuneable parameters live here. Key ones:

```python
# API keys
FOOTBALL_DATA_ORG_KEY = ""    # football-data.org
API_FOOTBALL_KEY      = ""    # api-football.com via RapidAPI
ODDSPAPI_KEY          = ""    # oddspapi.io

# Feature flags (auto-set based on key presence)
USE_ODDS_FEATURES  = bool(ODDSPAPI_KEY)
USE_XG_FEATURES    = bool(API_FOOTBALL_KEY)
USE_SQUAD_FEATURES = bool(API_FOOTBALL_KEY)

# ELO
ELO_K_BASE          = 32      # base K-factor
UPSET_K_MULTIPLIER  = 1.5     # multiplier when result is surprising
UPSET_THRESHOLD     = 0.4     # |actual - expected| to flag as upset

# Form
FORM_WINDOW         = 10      # last N matches for rolling form
FRIENDLY_WEIGHT     = 0.4     # weight for friendly matches

# Calibration weight schedule
RECAL_WEIGHT_EARLY  = 0.1    # < 8 WC matches played
RECAL_WEIGHT_MID    = 0.3    # 8-24 matches
RECAL_WEIGHT_LATE   = 0.6    # 24+ matches (knockout)

# Simulation
N_SIMULATIONS       = 10_000

# Market disagreement threshold
MARKET_DISAGREEMENT_FLAG_THRESHOLD = 0.10  # flag if > 10pp from Pinnacle
```

**Tournament weights** (used for form feature weighting):
```python
TOURNAMENT_WEIGHTS = {
    "FIFA World Cup": 1.5,
    "UEFA Euro": 1.3, "Copa América": 1.3,
    "AFC Asian Cup": 1.2, "Africa Cup of Nations": 1.2,
    "FIFA World Cup qualification": 1.0,
    "UEFA Nations League": 0.9,
    "Friendly": 0.4,
}
```

---

## Graceful Degradation

The system runs at reduced accuracy without API keys. Never raises unhandled errors for missing keys.

| Level | Condition | Impact |
|---|---|---|
| Full | All 3 API keys set | All 139 features, full accuracy |
| No odds | `ODDSPAPI_KEY` missing | Implied probs = 33/33/33 neutral prior. ~2-3% accuracy drop |
| No xG | `API_FOOTBALL_KEY` missing | Upset classifier uses ELO-only mode (less precise) |
| No fixtures | football-data.org down | Falls back to cached fixture file |
| Offline | No API access | Runs on cached data + pre-tournament models |

Pattern every fetcher follows:
```python
if not config.ODDSPAPI_KEY:
    logger.warning("Key not set — skipping")
    return None   # caller handles None gracefully
```

---

## Known Decisions & Why

**Config file convention:** All source files do `import config` — they read from `config.py`, which is gitignored. `config_template.py` is the blank version committed to the repo. Copy it to `config.py` and fill in your keys. Never put real keys in `config_template.py`.

**Why are there two separate models (group_stage vs knockout)?**
Draw frequency differs: ~25% in group stage, ~20% in knockouts. Incentive structures also differ fundamentally (dead rubbers, rotation in game 3 vs pure elimination pressure). One model for both would be a worse fit for each.

**Why refit only the calibration layer daily, not the full model?**
Retraining RF/XGBoost on 8–24 WC matches = catastrophic overfitting. The calibration layer (Platt scaling) only adjusts the probability mapping, not the decision boundaries — safe to update with small samples.

**Why OddsPapi over The Odds API?**
The Odds API's "500 credits" deplete at `markets × regions` per call — effectively ~83 calls total. OddsPapi uses a cooldown model instead. Critically, OddsPapi includes Pinnacle (the sharpest bookmaker in the world). The Odds API free tier does not include Pinnacle.

**Why martj42 as primary historical source?**
49k+ matches since 1872, includes `tournament` column for weighting, updated within days of matches, completely free with no auth. The `tournament` field is critical — it lets us weight WC matches 1.5×, qualifiers 1.0×, friendlies 0.4×.

**Why TimeSeriesSplit not standard cross-validation?**
Standard k-fold CV on time-series data leaks future results into training folds. TimeSeriesSplit enforces temporal ordering: fold N always trains on earlier data than it validates on. Fixes the data leakage bug in the original PL model.

**Why Bayesian updating with wide sigma for low-data teams?**
Panama, Fiji, etc. have almost no WC history. Wide sigma (0.35) means their actual WC results update their strength estimate fast. Brazil has narrow sigma (0.15) — the prior from decades of WC history is trusted more and updates slower.

---

## Common Debugging Patterns

### "Models not found"
```bash
# Models need training — run in this order
python -m src.models.train --qualifiers --start-year 2006 --end-year 2021
python -m src.models.ensemble
python -m src.models.calibrate
```

### "ELO state empty / using neutral prior 1750 for all teams"
```bash
# ELO seeds not scraped yet
python -m src.data.fetch_elo_seed
# Then re-initialise state
python -m pipeline.pretournament_setup --skip-squads --skip-xg
```

### "No fixture data"
```bash
# Key not set or request failed
python -c "import config_template as c; print(repr(c.FOOTBALL_DATA_ORG_KEY))"
python -m src.data.fetch_fixtures --force
```

### "NaN values in feature matrix"
The `_fill_nans()` function in `feature_pipeline.py` should prevent this. If NaNs appear, the issue is a new feature returning `None` that hasn't been added to the neutral fills dict. Add it to `neutral_fills` in `feature_pipeline.py`:
```python
neutral_fills = {
    "your_new_feature": 0.0,  # add here
    ...
}
```

### "Feature column mismatch (model expects X features, pipeline outputs Y)"
The model was trained on a different feature set than what the pipeline now generates. Fix:
```bash
python -m src.models.train --qualifiers  # retrain with current feature set
python -m src.models.ensemble
python -m src.models.calibrate
```

### "Live results not updating"
```bash
# Check what's in the live results file
python -c "
import pandas as pd
df = pd.read_csv('data/processed/wc_2026_results_live.csv')
print(df.tail(5)[['date','home_team','away_team','home_score','away_score']])
"
# Force refresh
python -m src.data.fetch_fixtures --force --results
```

### "Calibration getting worse over time (log-loss increasing)"
The recalibrator is overreacting to results. Reduce the weight:
```python
# In config_template.py, lower these:
RECAL_WEIGHT_MID  = 0.2   # was 0.3
RECAL_WEIGHT_LATE = 0.4   # was 0.6
```

### "API-Football rate limit hit (100/day)"
The daily pipeline uses ~12 requests. If you're over limit, check for accidental loops in `fetch_squads.py` or `fetch_xg.py`. Add a request counter check:
```python
# At top of any API-Football fetcher
if requests_today >= 90:
    logger.warning("Approaching API-Football daily limit — skipping")
    return None
```

---

## Test Suite

```bash
pytest tests/ -v              # full suite (~10 seconds, no API keys needed)
pytest tests/test_features.py # feature module tests only
pytest tests/test_elo.py      # ELO logic tests
pytest tests/test_upset_classifier.py  # upset classification tests
pytest tests/test_monte_carlo.py       # bracket + simulation tests
pytest tests/test_data_fetchers.py     # API graceful degradation tests
```

**All 101 tests pass without any API keys.** If a test is failing, it indicates a real regression — don't skip it.

---

## File-by-File Responsibility Map

### `src/data/`
| File | Reads | Writes | When |
|---|---|---|---|
| `fetch_results.py` | martj42 GitHub | `data/raw/international_results.csv` | Setup + daily |
| `fetch_fixtures.py` | football-data.org | `data/raw/wc_2026_fixtures.json`, `data/processed/wc_2026_results_live.csv` | Setup + daily |
| `fetch_squads.py` | API-Football | `data/raw/wc_2026_squads.json` | Setup + weekly |
| `fetch_odds.py` | OddsPapi | `data/cache/odds_cache.json` | Daily |
| `fetch_xg.py` | API-Football + StatsBomb | `data/cache/xg_cache.json`, `data/cache/statsbomb_wc_xg.parquet` | Setup + daily |
| `fetch_elo_seed.py` | eloratings.net | `data/raw/elo_seed_values.csv` | Once at setup |
| `team_names.py` | In-memory alias dict | Nothing (pure function) | Called by everything |

### `src/features/`
All feature modules have the same signature pattern:
```python
get_X_features(df, team_a, team_b, match_date, ...) -> dict
```
The `feature_pipeline.py` assembles all of them into a single flat dict, one-hot encodes confederations, fills NaNs, and returns the final feature vector.

### `src/models/`
| File | Purpose |
|---|---|
| `train.py` | Build training data, TimeSeriesSplit CV, train 3 base models, WC 2022 holdout eval |
| `ensemble.py` | Build OOF predictions, train meta-learner |
| `calibrate.py` | Platt scaling, calibration metrics, confidence tier assignment, bootstrap CI |
| `predict.py` | Load all models, generate calibrated predictions, format report |
| `shootout.py` | Bayesian shootout win probability, used by Monte Carlo |

### `src/updater/`
| File | Trigger | State it changes |
|---|---|---|
| `elo.py` | After each match | `data/processed/elo_state.json` |
| `bayesian_updater.py` | After each match | `data/processed/team_beliefs.json` |
| `group_tracker.py` | After each match | `data/processed/group_standings.json` |
| `recalibrator.py` | After each matchday | `models/{stage}/calibrator.pkl` |
| `confidence_decay.py` | At prediction time | Adjusts output, no file writes |

### `src/simulation/`
| File | Purpose |
|---|---|
| `bracket.py` | Group draw, simulate group stage, build R32 fixtures, simulate knockout rounds |
| `monte_carlo.py` | Orchestrate 10k full simulations, save `simulation_results.json` |
| `upset_classifier.py` | Classify each result → expected / lucky_upset / real_upset using xG + ELO |

### `src/reporting/`
| File | Purpose |
|---|---|
| `daily_report.py` | Assemble and print daily report, save `reports/YYYY-MM-DD.json` |
| `tournament_odds.py` | Format Monte Carlo results, compute day-over-day shifts |
| `performance_tracker.py` | Track log-loss/Brier/accuracy/vs-bookmaker across tournament |

---

## Accuracy Expectations

| Metric | Our target | Bookmaker benchmark |
|---|---|---|
| Match outcome accuracy | 52–54% | ~55–57% |
| Log-loss | < 1.0 | ~0.95 |
| Brier score | < 0.22 | ~0.20 |

World Cup prediction is harder than PL: 48 teams, sparse H2H data, single-elimination variance, squad quality gaps. Bookmakers are very hard to beat on raw accuracy. The realistic edge is:
- Better calibration on low-data teams (Panama, Fiji, Uzbekistan)
- Tournament simulation has no bookmaker vig (5–8% margin)
- xG-based upset detection flags real upsets before the market fully prices them in

---

## What NOT to Do

- **Don't retrain base models or meta-learner mid-tournament** — only the calibration layer should be refitted. The `recalibrator.py` does this correctly. If you retrain the full ensemble, it will overfit to 20–50 WC matches.
- **Don't use raw API-Football xG alongside StatsBomb xG in the same analysis** — they use different xG models. They're tracked separately via the `source` field.
- **Don't increase `N_SIMULATIONS` beyond 10,000 for daily runs** — diminishing returns vs time. 95% CI at N=10,000 for a 20% probability is already ±0.8pp.
- **Don't manually edit `elo_state.json`** — always go through `update_elo_state_file()` which enforces zero-sum and upset K-multiplier rules.
- **Don't commit `config_template.py` with real API keys** — API keys live in `config_template.py` (which the code actually reads), so double-check it's in `.gitignore` before any commit.

---

## Running the System

```bash
# One-time setup (see RUNBOOK.md for full detail)
python -m src.data.fetch_elo_seed
python -m pipeline.pretournament_setup --skip-squads --skip-xg
python -m src.data.fetch_squads
python -m src.data.fetch_xg --historical
python -m src.models.train --qualifiers --start-year 2006 --end-year 2021
python -m src.models.ensemble
python -m src.models.calibrate
python -m pipeline.backfill --year 2022   # validate before going live

# Every morning during the tournament
python -m pipeline.daily_run --matchday "Group Stage MD2"

# Faster (skip simulation)
python -m pipeline.daily_run --matchday "Group Stage MD2" --skip-sim

# Predict one specific match
python -m src.models.predict --match "France" "England" "2026-07-04" "QUARTER_FINAL"

# Re-read today's report
python -m src.reporting.daily_report

# Run tests
pytest tests/ -v
```

See `RUNBOOK.md` for the complete day-to-day operations guide including troubleshooting.

---

*Built in Claude.ai — June 2026*
*~9,000 lines of Python across 60 files*
*101 tests, all passing*
