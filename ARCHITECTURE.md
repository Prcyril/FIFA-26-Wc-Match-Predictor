# FIFA World Cup 2026 — Architecture & API Decisions
## Pre-Build Technical Reference

> This document locks in every structural decision before a line of code is written.  
> Read this alongside PLAN.md. Together they are the complete blueprint.

---

## Table of Contents

1. [API Decision Matrix](#1-api-decision-matrix)
2. [Data Source Deep-Dive](#2-data-source-deep-dive)
3. [Data Flow Diagram](#3-data-flow-diagram)
4. [Full File & Folder Structure](#4-full-file--folder-structure)
5. [File-by-File Responsibility Map](#5-file-by-file-responsibility-map)
6. [Key Design Decisions](#6-key-design-decisions)
7. [Config & Secrets Management](#7-config--secrets-management)
8. [Dependencies & Requirements](#8-dependencies--requirements)
9. [Graceful Degradation Rules](#9-graceful-degradation-rules)
10. [Pre-Tournament Checklist](#10-pre-tournament-checklist)

---

## 1. API Decision Matrix

Every data need mapped to a specific source, with rationale and fallback.

| Data Need | Primary Source | Why | Cost | Fallback |
|---|---|---|---|---|
| Historical international results (1872→) | **martj42/international_results** (GitHub CSV) | 49k+ matches, free, no auth, updated daily, includes tournament labels for weighting | Free | Kaggle mirror |
| Historical shootout results | **martj42/shootout_results** (GitHub CSV) | Same repo, separate file, all penalty shootout records | Free | Manual compilation |
| Historical WC xG (2018, 2022) | **StatsBomb Open Data** (GitHub JSON) | Free, event-level, includes xG per shot, covers 2018 & 2022 WC | Free | FBref via soccerdata |
| WC 2026 live fixtures & results | **football-data.org** (REST API) | Free tier includes World Cup, 10 req/min, clean JSON, no auth needed for basic fixtures | Free (registered) | API-Football free tier |
| WC 2026 live xG & match stats | **API-Football** (REST API) | Free tier 100 req/day, covers WC 2026, has xG, lineups, match stats | Free (100/day) | football-data.org paid |
| WC 2026 squads & player data | **API-Football** (REST API) | `/players?league=1&season=2026` endpoint specifically documented for WC 2026 | Free (100/day) | Manual squad CSV |
| Bookmaker odds | **OddsPapi** (REST API) | Free tier, 350+ bookmakers including **Pinnacle** (sharp line), 1X2 + Asian handicap + BTTS, ~0.88s cooldown | Free | The Odds API (500 credits/mo, no Pinnacle) |
| ELO seed values | **eloratings.net** (scraped once) | Most accurate international ELO ratings, used by serious researchers | Free (scrape) | FIFA ranking as proxy |
| FIFA rankings | **FIFA.com** (scraped once) | Official rankings, used as secondary feature | Free (scrape) | Cached CSV in repo |
| Venue metadata (altitude, coords) | **Static JSON in repo** | Venues are fixed — 16 stadiums, scrape once from Wikipedia | Free | Hard-coded dict |
| Group stage draw & seedings | **football-data.org** `/competitions/WC/teams` | Free, returns group assignments | Free | Static JSON in repo |

---

## 2. Data Source Deep-Dive

### 2.1 martj42/international_results — Primary Historical Source

```
URL:  https://raw.githubusercontent.com/martj42/international_results/master/results.csv
URL:  https://raw.githubusercontent.com/martj42/international_results/master/shootouts.csv
Auth: None
Format: CSV
Size: ~7MB (results), ~50KB (shootouts)
Update frequency: Within days of each match
```

**Columns in results.csv:**
```
date, home_team, away_team, home_score, away_score, tournament, city, country, neutral
```

**`tournament` values we care about for match weighting:**
```python
TOURNAMENT_WEIGHTS = {
    'FIFA World Cup':                   1.5,   # highest weight
    'UEFA Euro':                        1.3,
    'Copa América':                     1.3,
    'AFC Asian Cup':                    1.2,
    'AFCON':                            1.2,
    'FIFA World Cup qualification':     1.0,
    'UEFA Nations League':              0.9,
    'CONCACAF Gold Cup':                0.9,
    'Friendly':                         0.4,
}
```

**Why we also use the shootouts file:**
- Separate CSV with every penalty shootout result
- Columns: `date, home_team, away_team, winner, first_shooter`
- Used to build per-team shootout win rate for the shootout sub-model

---

### 2.2 football-data.org — Live WC 2026 Fixtures & Results

```
Base URL: https://api.football-data.org/v4
Auth:     X-Auth-Token header (free registration)
Rate:     10 req/min (free tier)
WC code:  /competitions/WC
```

**Endpoints we use:**

```python
# All WC 2026 fixtures
GET /competitions/WC/matches?season=2026

# Group standings (for qualification flags)  
GET /competitions/WC/standings?season=2026

# Team list with group assignments
GET /competitions/WC/teams?season=2026
```

**What it gives us (free tier):**
- All 104 fixture dates, times, venues
- Match results as they come in
- Group standings (points, GD, qualified status)
- Basic team metadata

**What it doesn't give us (free tier):**
- xG (no xG on any free tier)
- Player-level stats
- Live odds
- Lineups

**Rate limit strategy:** Cache all responses locally. Poll for results once per day at 06:00, not continuously. 10 req/min is plenty for daily batch updates.

---

### 2.3 API-Football — xG, Match Stats, Squads

```
Base URL: https://v3.football.api-sports.io
Auth:     x-rapidapi-key header (free registration)
Rate:     100 req/day (free tier)
WC ID:    league=1, season=2026
```

**Endpoints we use:**

```python
# Live/completed match stats including xG
GET /fixtures/statistics?fixture={fixture_id}

# Squad lists for all WC teams
GET /players?league=1&season=2026&page=1   # paginated

# Lineups for completed matches
GET /fixtures/lineups?fixture={fixture_id}

# Events (goals, cards, subs) for upset classification
GET /fixtures/events?fixture={fixture_id}
```

**Rate limit strategy:** 100 req/day is tight. Budget carefully:
```
Daily allocation:
  - Match stats (xG) for yesterday's matches:  ~8 req/day max (8 group games/day)
  - Lineup check for today's matches:           ~4 req/day
  - Squad update (once per week):               ~5 req (paginated)
  - Buffer:                                     ~83 remaining
Total:                                         ~100/day ✓
```

**For squad data:** Pull once pre-tournament, cache to `data/raw/wc_2026_squads.json`. Only re-pull if a major injury is reported.

---

### 2.4 OddsPapi — Bookmaker Odds (Primary Odds Source)

```
Base URL: https://api.oddspapi.io/v4
Auth:     API key (free registration)
Rate:     ~0.88s cooldown between calls (free tier)
Coverage: 350+ bookmakers including Pinnacle (sharp line)
```

**Why OddsPapi over The Odds API:**
- The Odds API's 500 "credits" deplete fast — each call costs `markets × regions` credits. Querying 3 markets in 2 regions = 6 credits per call → ~83 calls total. Not enough for a 39-day tournament.
- OddsPapi's free tier is per-request with a cooldown, not a credit budget. Much more workable for daily batch pulls.
- Critically: OddsPapi includes **Pinnacle**, the sharpest bookmaker in the world. Pinnacle's lines are the closest thing to true market probability. The Odds API free tier does not include Pinnacle.

**Endpoints we use:**

```python
# Pre-match odds for today's fixtures
GET /v4/sports/soccer/odds?tournamentName=World+Cup&markets=h2h,totals,btts

# Historical closing odds (for model training features)
GET /v4/sports/soccer/historical?date={YYYY-MM-DD}&tournamentName=World+Cup
```

**Implied probability extraction (vig removal):**
```python
def odds_to_implied_prob(home_odds, draw_odds, away_odds):
    """Remove bookmaker margin (vig) using basic normalisation."""
    raw = [1/home_odds, 1/draw_odds, 1/away_odds]
    total = sum(raw)
    return [p / total for p in raw]  # normalised to sum to 1.0
```

**What we extract per match:**
- `implied_prob_home`, `implied_prob_draw`, `implied_prob_away`
- `market_confidence` = 1 / spread width (tighter spread = more confident market)
- `pinnacle_home_prob`, `pinnacle_draw_prob`, `pinnacle_away_prob` (Pinnacle specifically as sharp benchmark)
- `market_disagreement_score` = |our_prob - pinnacle_prob| (flag if > 0.10)

---

### 2.5 StatsBomb Open Data — Historical WC xG

```
URL:  https://github.com/statsbomb/open-data
Auth: None
Format: JSON (event-level, per match file)
Covers: 2018 WC (Russia), 2022 WC (Qatar) — full event data with xG
Package: statsbombpy (pip install statsbombpy)
```

**What we use it for:**
- Historical xG per match for 2018 and 2022 WC
- Used to build the upset classifier training set (real vs lucky upsets)
- Used to validate our xG-based features against ground truth

**Not available:** WC 2026 live xG (we use API-Football for that)

```python
from statsbombpy import sb

# Get all WC 2022 matches
matches = sb.matches(competition_id=43, season_id=106)

# Get shots with xG for a specific match
events = sb.events(match_id=match_id)
shots = events[events['type'] == 'Shot'][['xg', 'team', 'minute']]
```

---

### 2.6 eloratings.net — ELO Seed Values (One-Time Scrape)

```
URL:  https://www.eloratings.net/
Auth: None (public website)
When: Scrape once before tournament, save to data/raw/elo_seed_values.csv
```

This gives us starting ELO values for all 48 WC teams. From that point, our `elo.py` updater takes over and updates ratings after every match result.

---

## 3. Data Flow Diagram

```
PRE-TOURNAMENT (one-time setup)
═══════════════════════════════
martj42 CSV          →  fetch_results.py    →  data/raw/international_results.csv
martj42 shootouts    →  fetch_results.py    →  data/raw/shootout_results.csv
StatsBomb GitHub     →  fetch_xg.py         →  data/cache/statsbomb_wc_xg.parquet
eloratings.net       →  fetch_elo_seed.py   →  data/raw/elo_seed_values.csv
football-data.org    →  fetch_fixtures.py   →  data/raw/wc_2026_fixtures.json
API-Football         →  fetch_squads.py     →  data/raw/wc_2026_squads.json
Wikipedia/static     →  (manual)            →  data/raw/venue_metadata.json
                              ↓
                     feature_pipeline.py
                              ↓
                     data/processed/features_pretournament.parquet
                              ↓
                     train.py → models/group_stage/*.pkl
                             → models/knockout/*.pkl
                             → models/shootout/*.pkl

DAILY DURING TOURNAMENT (06:00 run)
════════════════════════════════════
football-data.org    →  fetch_fixtures.py   →  yesterday's results + today's fixtures
API-Football         →  fetch_xg.py         →  xG for yesterday's matches
API-Football         →  fetch_fixtures.py   →  lineups for today
OddsPapi             →  fetch_odds.py       →  today's odds
                              ↓
              daily_run.py orchestrates:
                              ↓
        upset_classifier.py  (classify yesterday's results)
                ↓
        elo.py               (update ELO ratings)
                ↓
        bayesian_updater.py  (update team beliefs)
                ↓
        group_tracker.py     (update group standings + qualification flags)
                ↓
        recalibrator.py      (refit calibration layer)
                ↓
        feature_pipeline.py  (rebuild features for today's matches)
                ↓
        predict.py           (generate today's predictions)
                ↓
        monte_carlo.py       (re-run 10k tournament simulations)
                ↓
        daily_report.py      (output: predictions + model health + tournament odds)
```

---

## 4. Full File & Folder Structure

```
wc_predictor/
│
├── README.md                            # Setup guide and quick start
├── PLAN.md                              # Project plan (what we're building and why)
├── ARCHITECTURE.md                      # This file — technical decisions
├── requirements.txt                     # Python dependencies
├── config.py                            # API keys + paths (gitignored)
├── config_template.py                   # Safe committed version
├── .env.example                         # Environment variable template
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── international_results.csv    # martj42 — 49k+ historical results
│   │   ├── shootout_results.csv         # martj42 — all penalty shootout records
│   │   ├── wc_2026_fixtures.json        # football-data.org — all 104 fixtures
│   │   ├── wc_2026_groups.json          # group assignments + seedings
│   │   ├── wc_2026_squads.json          # API-Football — squad lists per team
│   │   ├── elo_seed_values.csv          # eloratings.net — pre-tournament ELO
│   │   ├── fifa_rankings.csv            # FIFA.com rankings — pre-tournament
│   │   └── venue_metadata.json          # 16 stadiums: lat/lon, altitude, climate
│   │
│   ├── processed/
│   │   ├── features_pretournament.parquet   # full feature matrix (pre GW1)
│   │   ├── features_live.parquet            # updated daily during tournament
│   │   ├── wc_2026_results_live.csv         # accumulates match results live
│   │   ├── elo_state.json                   # current ELO for all 48 teams
│   │   ├── team_beliefs.json                # Bayesian belief distributions
│   │   └── group_standings.json             # live group table + qualification flags
│   │
│   └── cache/
│       ├── odds_cache.json                  # OddsPapi responses (timestamped)
│       ├── xg_cache.json                    # API-Football xG per match
│       └── statsbomb_wc_xg.parquet         # StatsBomb historical WC xG
│
├── models/
│   ├── group_stage/
│   │   ├── base_rf.pkl                  # Random Forest (group stage)
│   │   ├── base_xgb.pkl                 # XGBoost (group stage)
│   │   ├── base_lr.pkl                  # Logistic Regression (group stage)
│   │   ├── meta_learner.pkl             # Stacking meta-learner (group stage)
│   │   └── calibrator.pkl               # Platt scaling (group stage)
│   │
│   ├── knockout/
│   │   ├── base_rf.pkl                  # Random Forest (knockout)
│   │   ├── base_xgb.pkl                 # XGBoost (knockout)
│   │   ├── base_lr.pkl                  # Logistic Regression (knockout)
│   │   ├── meta_learner.pkl             # Stacking meta-learner (knockout)
│   │   └── calibrator.pkl               # Platt scaling (knockout)
│   │
│   ├── shootout/
│   │   └── shootout_model.pkl           # Penalty shootout sub-model
│   │
│   └── snapshots/
│       └── .gitkeep                     # Daily model snapshots archived here
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/                            # All external data fetching
│   │   ├── __init__.py
│   │   ├── fetch_results.py             # martj42 downloader + daily updater
│   │   ├── fetch_fixtures.py            # football-data.org fixtures, groups, results
│   │   ├── fetch_squads.py              # API-Football squad lists + player data
│   │   ├── fetch_odds.py                # OddsPapi pre-match + historical odds
│   │   ├── fetch_xg.py                  # API-Football live xG + StatsBomb historical
│   │   ├── fetch_elo_seed.py            # eloratings.net one-time scraper
│   │   └── team_names.py                # fuzzy name matching across data sources
│   │
│   ├── features/                        # Feature engineering
│   │   ├── __init__.py
│   │   ├── form_features.py             # rolling form, time decay, friendly weighting
│   │   ├── h2h_features.py              # head-to-head history features
│   │   ├── elo_features.py              # ELO ratings + momentum
│   │   ├── squad_features.py            # squad strength, top-5 league %, availability
│   │   ├── tournament_features.py       # stage, pressure flags, group dynamics
│   │   ├── venue_features.py            # host nation, altitude, climate, rest days
│   │   ├── odds_features.py             # implied probs, vig removal, disagreement score
│   │   ├── confederation_features.py    # confederation tier, historical WC performance
│   │   └── feature_pipeline.py          # assembles all modules into final matrix
│   │
│   ├── models/                          # ML model training and inference
│   │   ├── __init__.py
│   │   ├── train.py                     # pre-tournament training on WC 2010-2022
│   │   ├── predict.py                   # generate predictions for given fixtures
│   │   ├── ensemble.py                  # stacking: base models → meta-learner
│   │   ├── calibrate.py                 # Platt scaling / isotonic regression
│   │   └── shootout.py                  # penalty shootout win probability sub-model
│   │
│   ├── updater/                         # Daily live updating system
│   │   ├── __init__.py
│   │   ├── elo.py                       # ELO update with upset K-multiplier
│   │   ├── bayesian_updater.py          # team belief distribution updating
│   │   ├── recalibrator.py              # daily calibration layer refit
│   │   ├── group_tracker.py             # live group standings + qualification flags
│   │   └── confidence_decay.py          # staleness penalty on old predictions
│   │
│   ├── simulation/                      # Tournament simulation
│   │   ├── __init__.py
│   │   ├── monte_carlo.py               # 10,000 full tournament simulations
│   │   ├── bracket.py                   # bracket logic: group → R32 → knockout
│   │   └── upset_classifier.py          # real vs lucky upset detection (xG-based)
│   │
│   └── reporting/                       # Output generation
│       ├── __init__.py
│       ├── daily_report.py              # today's predictions + model health
│       ├── tournament_odds.py           # round-by-round survival probabilities
│       └── performance_tracker.py       # log-loss, Brier, vs bookmaker tracking
│
├── pipeline/
│   ├── __init__.py
│   ├── daily_run.py                     # main daily orchestrator (Steps 1-9)
│   ├── pretournament_setup.py           # one-time: data download, ELO seed, train
│   └── backfill.py                      # backfill historical WC predictions for CV
│
├── notebooks/
│   ├── 01_data_exploration.ipynb        # explore martj42 + StatsBomb datasets
│   ├── 02_feature_engineering.ipynb     # build and validate all features
│   ├── 03_model_training.ipynb          # train, stack, evaluate base models
│   ├── 04_calibration_analysis.ipynb    # calibration curves vs bookmaker
│   └── 05_monte_carlo_simulation.ipynb  # simulate tournament, analyse outputs
│
└── tests/
    ├── __init__.py
    ├── test_features.py                 # unit tests for each feature module
    ├── test_elo.py                      # ELO update logic + upset K-multiplier
    ├── test_upset_classifier.py         # real vs lucky upset classification
    ├── test_monte_carlo.py              # bracket logic + simulation outputs
    └── test_data_fetchers.py            # graceful degradation without API keys
```

---

## 5. File-by-File Responsibility Map

### `src/data/`

| File | Reads from | Writes to | Runs when |
|---|---|---|---|
| `fetch_results.py` | martj42 GitHub raw CSV | `data/raw/international_results.csv`, `shootout_results.csv` | Pre-tournament + daily |
| `fetch_fixtures.py` | football-data.org API | `data/raw/wc_2026_fixtures.json`, `data/processed/wc_2026_results_live.csv` | Pre-tournament + daily |
| `fetch_squads.py` | API-Football API | `data/raw/wc_2026_squads.json` | Pre-tournament + weekly |
| `fetch_odds.py` | OddsPapi API | `data/cache/odds_cache.json` | Daily (today's matches only) |
| `fetch_xg.py` | API-Football + StatsBomb | `data/cache/xg_cache.json`, `data/cache/statsbomb_wc_xg.parquet` | Daily (yesterday's matches) |
| `fetch_elo_seed.py` | eloratings.net | `data/raw/elo_seed_values.csv` | One-time pre-tournament |
| `team_names.py` | All sources | In-memory mapping dict | Called by all feature modules |

### `src/features/`

| File | Primary inputs | Output columns |
|---|---|---|
| `form_features.py` | `international_results.csv` | `form_pts_avg`, `goals_scored_avg`, `goals_conceded_avg`, `win_rate`, `clean_sheet_rate`, `form_trend` |
| `h2h_features.py` | `international_results.csv` | `h2h_win_rate_alltime`, `h2h_win_rate_10yr`, `h2h_gd_avg`, `h2h_competitive_record`, `last_meeting_result` |
| `elo_features.py` | `elo_state.json`, `elo_seed_values.csv` | `elo_a`, `elo_b`, `elo_diff`, `elo_momentum_a`, `elo_momentum_b`, `fifa_rank_diff` |
| `squad_features.py` | `wc_2026_squads.json` | `avg_club_tier_a`, `top5_league_pct_a`, `star_available_a`, `squad_depth_a` |
| `tournament_features.py` | `group_standings.json`, fixture context | `stage_group`, `stage_knockout`, `group_game_num`, `qualified_a`, `qualified_b`, `must_win_a`, `pressure_delta` |
| `venue_features.py` | `venue_metadata.json`, fixture context | `host_nation_a`, `host_nation_b`, `continent_advantage`, `days_rest_a`, `days_rest_b`, `altitude_flag`, `travel_distance_a` |
| `odds_features.py` | `odds_cache.json` | `implied_prob_a`, `implied_prob_draw`, `implied_prob_b`, `market_confidence`, `market_disagreement_score` |
| `confederation_features.py` | `international_results.csv`, static map | `confederation_a`, `confederation_b`, `historical_wc_avg_round_a`, `style_index_a` |
| `feature_pipeline.py` | All above modules | Final `pd.DataFrame` with all features, indexed by `match_id` |

### `src/updater/`

| File | Trigger | What it changes |
|---|---|---|
| `elo.py` | After each match result | `data/processed/elo_state.json` |
| `bayesian_updater.py` | After each match result | `data/processed/team_beliefs.json` |
| `group_tracker.py` | After each match result | `data/processed/group_standings.json` |
| `recalibrator.py` | After each full matchday | `models/group_stage/calibrator.pkl` or `models/knockout/calibrator.pkl` |
| `confidence_decay.py` | Called during prediction | Adjusts output confidence, no file writes |

### `src/simulation/`

| File | Inputs | Outputs |
|---|---|---|
| `bracket.py` | `wc_2026_fixtures.json`, `group_standings.json` | Next possible fixtures for all teams, bracket state |
| `monte_carlo.py` | `bracket.py`, `predict.py`, `shootout.py` | `P(team → each round)`, `P(team wins WC)` |
| `upset_classifier.py` | Match result + xG from `xg_cache.json` + odds | `"expected_result"` / `"real_upset"` / `"lucky_upset"` |

---

## 6. Key Design Decisions

### Decision 1: Parquet over CSV for processed features
Parquet is 5–10x smaller and 10–50x faster to read than CSV for columnar data. Feature matrices with 100+ columns across thousands of matches will be noticeably slow in CSV. No external dependency — pandas reads parquet natively with `pyarrow`.

### Decision 2: Separate group_stage and knockout model directories
These are trained on different data distributions (draw rate, rotation, incentive structure). Keeping them in separate folders makes it impossible to accidentally load the wrong calibrator.

### Decision 3: OddsPapi over The Odds API
The Odds API's credit system burns through the free tier in ~83 calls. OddsPapi's free tier uses a cooldown model instead, which is much more workable for daily batch pulls during a 39-day tournament. The Pinnacle access is the decisive factor — it's the sharpest line and our primary calibration benchmark.

### Decision 4: football-data.org for fixtures, API-Football for stats
football-data.org has cleaner fixture/results structure and no rate limit concern for daily batch pulls. API-Football has xG and lineup data that football-data.org doesn't. Use each for what it's good at, not one for everything.

### Decision 5: Calibration layer refit, not full model retrain
Retraining the full ensemble on 8–24 WC matches would overfit catastrophically. Refitting only the Platt scaling calibration layer on in-tournament results is safe — it only adjusts the probability mapping, not the underlying decision boundaries. The base models stay frozen from pre-tournament training.

### Decision 6: StatsBomb for historical xG, API-Football for live xG
StatsBomb's open data covers 2018 and 2022 WC with event-level detail — used to build the upset classifier's training set and validate xG features. API-Football provides 2026 live xG for daily upset classification. Don't mix them in the same pipeline without normalisation — StatsBomb xG values use a different model than API-Football's.

### Decision 7: JSON for state files, Parquet for feature matrices
ELO ratings, team beliefs, group standings are small key-value stores that change daily — JSON is human-readable, easy to inspect and debug. Feature matrices are large columnar datasets — Parquet is the right format.

### Decision 8: team_names.py as the single name normalisation layer
martj42 uses "United States", API-Football uses "USA", football-data.org uses "United States of America". Every data fetcher passes team names through `team_names.py` before writing to disk. This is the same fuzzy matching approach already proven in the PL predictor.

### Decision 9: Graceful degradation without API keys
All fetchers check for their API key before making any request. If missing, they log a warning and return cached data or None. The feature pipeline handles None gracefully — missing odds features get filled with confederation-average priors. The model can run pre-match without any live API data if needed.

---

## 7. Config & Secrets Management

### config_template.py (committed to git)

```python
# config_template.py — copy this to config.py and fill in your keys

# Data paths
DATA_DIR = "data"
RAW_DIR = "data/raw"
PROCESSED_DIR = "data/processed"
CACHE_DIR = "data/cache"
MODELS_DIR = "models"

# API keys — leave empty if not yet activated
FOOTBALL_DATA_ORG_KEY = ""       # Free: https://www.football-data.org/client/register
API_FOOTBALL_KEY = ""            # Free: https://www.api-football.com/
ODDSPAPI_KEY = ""                # Free: https://oddspapi.io/

# Model settings
N_SIMULATIONS = 10_000
FRIENDLY_WEIGHT = 0.4
FORM_WINDOW = 10
UPSET_K_MULTIPLIER = 1.5
ELO_K_BASE = 32
CONFIDENCE_DECAY_RATE = 0.95
UPSET_PENALTY_RATE = 0.9

# Feature flags
USE_ODDS_FEATURES = True         # set False if no OddsPapi key
USE_XG_FEATURES = True           # set False if no API-Football key
USE_SQUAD_FEATURES = True        # set False if squad data unavailable

# Tournament IDs
FOOTBALL_DATA_WC_CODE = "WC"
API_FOOTBALL_WC_LEAGUE = 1
API_FOOTBALL_WC_SEASON = 2026
```

### .gitignore additions

```gitignore
config.py
.env
data/raw/*.csv
data/raw/*.json
data/processed/
data/cache/
models/*.pkl
models/group_stage/
models/knockout/
models/snapshots/
*.pyc
__pycache__/
.DS_Store
```

---

## 8. Dependencies & Requirements

### requirements.txt

```
# Core data
pandas>=2.0
numpy>=1.24
pyarrow>=12.0        # Parquet support
requests>=2.31       # API calls
beautifulsoup4>=4.12 # eloratings.net scraping

# ML models
scikit-learn>=1.3
xgboost>=2.0
lightgbm>=4.0

# StatsBomb data
statsbombpy>=1.0

# Utilities
python-dotenv>=1.0   # env var management
thefuzz>=0.20        # fuzzy team name matching (from PL predictor)
tqdm>=4.65           # progress bars for long data pulls

# Notebooks (optional)
jupyter>=1.0
matplotlib>=3.7
seaborn>=0.12
```

### Python version
3.10+ (for `match` statement syntax, optional but cleaner)

---

## 9. Graceful Degradation Rules

The model must run even if some APIs are unavailable. Priority order:

```
LEVEL 0 — Full mode (all APIs active)
  martj42 ✓ + football-data.org ✓ + API-Football ✓ + OddsPapi ✓
  → All features available, highest accuracy

LEVEL 1 — No odds (OddsPapi key missing/rate limited)
  → USE_ODDS_FEATURES = False
  → Fill implied_prob_* with confederation-average prior
  → market_disagreement_score = NaN (excluded from model)
  → Accuracy drops ~2-3% — still usable

LEVEL 2 — No xG (API-Football key missing/rate limited)
  → USE_XG_FEATURES = False
  → Upset classifier falls back to ELO-only mode
  → Type A vs Type B upset distinction becomes less reliable
  → Still runs, but upset handling is cruder

LEVEL 3 — No live fixtures (football-data.org down)
  → Fall back to cached fixture file from pre-tournament setup
  → Can't update results automatically
  → Daily run requires manual result entry in wc_2026_results_live.csv

LEVEL 4 — Offline mode (no API access at all)
  → martj42 CSV cached locally ✓
  → ELO state from last successful run ✓
  → Pre-tournament feature matrix ✓
  → Pre-tournament models ✓
  → Can still generate predictions — just stale features
```

Every fetcher follows this pattern:

```python
def fetch_odds(match_id: str) -> dict | None:
    if not config.ODDSPAPI_KEY:
        logger.warning("OddsPapi key not set — skipping odds fetch")
        return None
    try:
        response = requests.get(...)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as e:
        logger.error(f"Odds fetch failed for {match_id}: {e}")
        return None  # caller handles None gracefully
```

---

## 10. Pre-Tournament Checklist

Run `pipeline/pretournament_setup.py` which executes these steps in order:

```
[ ] 1. Register for football-data.org free API key
[ ] 2. Register for API-Football free API key
[ ] 3. Register for OddsPapi free API key
[ ] 4. Copy config_template.py → config.py, fill in keys
[ ] 5. pip install -r requirements.txt
[ ] 6. python -m src.data.fetch_results              # download martj42 CSV (~7MB)
[ ] 7. python -m src.data.fetch_elo_seed             # scrape eloratings.net
[ ] 8. python -m src.data.fetch_fixtures             # pull WC 2026 fixture list
[ ] 9. python -m src.data.fetch_squads               # pull all 48 squad lists
[ ] 10. python -m src.data.fetch_xg                  # pull StatsBomb historical WC xG
[ ] 11. python -m src.features.feature_pipeline      # build pre-tournament feature matrix
[ ] 12. python -m src.models.train                   # train group + knockout + shootout models
[ ] 13. python -m pipeline.backfill                  # validate on WC 2022 holdout
[ ] 14. Check performance_tracker output             # confirm log-loss < 1.0 on 2022 holdout
[ ] 15. python -m pipeline.daily_run --dry-run       # test daily pipeline without writing
```

**API key registration links:**
- football-data.org: https://www.football-data.org/client/register
- API-Football: https://www.api-football.com/ (RapidAPI account)
- OddsPapi: https://oddspapi.io/

---

*Last updated: June 2026*  
*Read alongside: PLAN.md*
