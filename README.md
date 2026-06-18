
# WC 2026 Predictor

ML prediction system for the FIFA World Cup 2026. Predicts match outcomes, simulates the full tournament bracket via Monte Carlo, and recalibrates daily as results come in.

Built as an extension of the Premier League predictor codebase. Personal use and a small circle of friends — not commercial.

---

## What it does

- **Match predictions** — calibrated win/draw/loss probabilities with HIGH/MED/LOW/TOSS confidence tiers
- **Tournament simulation** — 10,000 Monte Carlo runs to produce outright winner odds and round-by-round survival probabilities
- **Daily recalibration** — ELO updates, Bayesian team belief updating, and calibration layer refit after each matchday
- **Upset detection** — classifies results as expected, lucky upset (Type A), or real upset (Type B) using xG
- **Bookmaker benchmark** — tracks our log-loss vs Pinnacle's implied probabilities across the tournament

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

```bash
cp config_template.py config.py
# Edit config.py and add your free API keys (see API Keys section below)
```

### 3. One-time setup

```bash
python -m pipeline.pretournament_setup
```

This downloads the martj42 dataset, scrapes ELO seeds, fetches WC 2026 fixtures and squads, and initialises all state files.

### 4. Train models

```bash
python -m src.models.train --qualifiers
python -m src.models.ensemble
python -m src.models.calibrate
```

### 5. Validate on WC 2022 holdout

```bash
python -m pipeline.backfill --year 2022
```

### 6. Daily run (during the tournament)

```bash
python -m pipeline.daily_run --matchday "Group Stage MD1"
```

Run this once per day (suggested 06:00 local time). It pulls results, updates ELO and team beliefs, refits calibration, re-runs simulation, generates today's predictions, and prints the daily report.

---

## API Keys

All APIs have free tiers. Register and add keys to `config.py`.

| API | What for | Free tier | Register |
|---|---|---|---|
| football-data.org | WC fixtures, results, standings | 10 req/min | https://www.football-data.org/client/register |
| API-Football | Live xG, squads, lineups | 100 req/day | https://www.api-football.com/ (RapidAPI) |
| OddsPapi | Bookmaker odds (incl. Pinnacle) | Cooldown-based | https://oddspapi.io/ |

The system runs without any API keys using cached data and neutral priors — just with reduced feature quality. See `ARCHITECTURE.md §9` for the graceful degradation levels.

---

## Project Structure

```
wc_predictor/
├── config_template.py       # Copy to config.py and fill in API keys
├── requirements.txt
├── PLAN.md                  # What we're building and why
├── ARCHITECTURE.md          # Every technical decision with rationale
│
├── data/
│   ├── raw/                 # Downloaded datasets (gitignored)
│   ├── processed/           # Feature matrices, live state files (gitignored)
│   └── cache/               # API response caches (gitignored)
│
├── models/                  # Trained model files (gitignored)
│   ├── group_stage/
│   ├── knockout/
│   └── shootout/
│
├── src/
│   ├── data/                # Data fetchers (martj42, football-data.org, API-Football, OddsPapi)
│   ├── features/            # Feature engineering (form, H2H, ELO, squad, venue, etc.)
│   ├── models/              # Training, ensemble stacking, calibration, prediction
│   ├── updater/             # Daily live updating (ELO, Bayesian, recalibration, group tracker)
│   ├── simulation/          # Monte Carlo bracket + upset classifier
│   └── reporting/           # Daily report, tournament odds, performance tracker
│
├── pipeline/
│   ├── pretournament_setup.py   # One-time setup
│   ├── daily_run.py             # Daily orchestrator (9 steps)
│   └── backfill.py             # Historical validation
│
├── notebooks/               # Jupyter notebooks for exploration and analysis
└── tests/                   # pytest test suite (101 tests)
```

---

## Daily Pipeline (9 steps)

```
06:00  Pull overnight match results
06:05  Classify results → expected / real upset / lucky upset
06:10  Update ELO ratings (upset K-multiplier applied)
06:15  Bayesian update team belief distributions
06:20  Update group standings + refit calibration layer
06:25  Re-run Monte Carlo simulation (10,000 iterations)
06:30  Generate updated predictions for today's matches
06:35  Flag predictions that shifted > 10% vs yesterday
       Output: predictions + tournament odds + model health report
```

---

## Model Architecture

```
Base models (Level 0):
  RandomForest  +  XGBoost  +  Logistic Regression
              ↓ out-of-fold predictions
  Meta-learner (Logistic Regression) — stacking Level 1
              ↓
  Platt scaling calibration layer  ← refitted daily during tournament
              ↓
  Calibrated probabilities + confidence tier (HIGH/MED/LOW/TOSS)
```

Two separate models: group stage and knockout (different draw rates and incentive structures).

---

## Accuracy Expectations

| Metric | Our target | Bookmaker benchmark |
|---|---|---|
| Match outcome accuracy | 52–54% | ~55–57% |
| Log-loss | < 1.0 | ~0.95 |
| Brier score | < 0.22 | ~0.20 |

Bookmakers are hard to beat on raw accuracy. Our realistic edge is better calibration on low-data teams (Panama, Morocco, Uzbekistan) and tournament simulation without bookmaker vig.

---

## Running Tests

```bash
pytest tests/ -v
```

101 tests, ~10 seconds. All tests run without any API keys.

---

## Data Sources

| Source | Data | Auth |
|---|---|---|
| martj42/international_results (GitHub) | 49k+ historical results since 1872 | None |
| StatsBomb Open Data (GitHub) | WC 2018 + 2022 event-level xG | None |
| eloratings.net | International ELO seed values | None (scraped) |
| football-data.org | WC 2026 fixtures, results, standings | Free key |
| API-Football | Live xG, squads, lineups | Free key (100/day) |
| OddsPapi | Bookmaker odds (Pinnacle + 350 others) | Free key |

---

## Notebooks

| Notebook | Contents |
|---|---|
| `01_data_exploration` | Dataset overview, outcome distributions, team coverage, H2H tables |
| `02_feature_engineering` | All feature modules with distributions and correlation analysis |
| `03_model_training` | Training, TimeSeriesSplit CV, stacking, WC 2022 holdout evaluation |
| `04_calibration_analysis` | Calibration curves, tier accuracy, vs bookmaker, decay visualisation |
| `05_monte_carlo_simulation` | Tournament winner odds, survival charts, bracket grids, convergence |

---

*Read `PLAN.md` for the full project rationale. Read `ARCHITECTURE.md` for every technical decision.*
