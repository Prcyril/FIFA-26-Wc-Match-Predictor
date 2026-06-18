# FIFA World Cup 2026 — ML Prediction System
## Project Plan & Architecture

> Adapted from the Premier League Predictor codebase. Built for personal use and a small circle of friends.  
> Tournament: June 11 – July 19, 2026 | 48 teams | 104 matches | USA, Canada, Mexico

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [How It Differs From the PL Model](#2-how-it-differs-from-the-pl-model)
3. [Feature Set](#3-feature-set)
4. [Model Architecture](#4-model-architecture)
5. [Calibration & Online Learning System](#5-calibration--online-learning-system)
6. [Upset Detection & Anomaly Handling](#6-upset-detection--anomaly-handling)
7. [Monte Carlo Tournament Simulator](#7-monte-carlo-tournament-simulator)
8. [Data Sources](#8-data-sources)
9. [Daily Pipeline](#9-daily-pipeline)
10. [File Structure](#10-file-structure)
11. [Build Roadmap](#11-build-roadmap)
12. [Temporal Validation Strategy](#12-temporal-validation-strategy)
13. [Live Data Hooks](#13-live-data-hooks-design-now-build-later)
14. [Accuracy Expectations](#14-accuracy-expectations)

---

## 1. Project Overview

### Goals
- **Goal 1:** Predict match outcomes (W/D/L) for every World Cup match with calibrated probabilities
- **Goal 2:** Simulate the full tournament (Monte Carlo) to produce round-by-round survival probabilities and outright winner odds
- **Goal 3:** Recalibrate automatically after each matchday so the model gets smarter as the tournament progresses
- **Goal 4:** Detect and correctly handle upsets — distinguishing lucky flukes from genuine underdog performances

### Prediction Targets

| Target | Type | Priority |
|---|---|---|
| Match outcome (W/D/L) | Multiclass classification | P0 — Primary |
| Both teams to score | Binary classification | P1 |
| Over/under 2.5 goals | Binary classification | P1 |
| Tournament winner (outright) | Monte Carlo simulation | P1 |
| Round reached per team | Monte Carlo simulation | P1 |
| Correct score | Multinomial (harder) | P3 — Future |

---

## 2. How It Differs From the PL Model

The PL predictor is the foundation. Key differences for international football:

| PL Feature | World Cup Equivalent | Change Required |
|---|---|---|
| Rolling club form (6 matches) | Rolling international form (10–12 matches) | Wider window — teams play far fewer games per year |
| Home advantage flag | Venue / host nation flag | USA/Mexico/Canada get boost |
| ELO ratings (club-seeded) | International ELO (eloratings.net seeded) | Different seed data, same `elo.py` logic |
| xG from FBref | StatsBomb open data / FBref international | Patchier but available |
| Bookmaker odds | Same — carry straight over | No change needed |
| League table position | Group stage position / tournament seeding | Only meaningful post group stage |
| Promoted team priors | Debutant / low-data nation priors | Confederation average as Bayesian prior |
| Head-to-head history | Same but longer lookback | Goes back to 1872 via martj42 dataset |

**What carries over unchanged:**
- `TimeSeriesSplit` cross-validation logic
- Bookmaker odds → implied probability feature engineering
- Confidence tier labels (HIGH / MED / LOW / TOSS)
- `performance_report.py`
- Calibration pipeline (Platt scaling / isotonic regression)

---

## 3. Feature Set

### 3.1 Form & Results
*(Adapted for data sparsity — international teams play ~10 games/year)*

| Feature | Notes |
|---|---|
| Rolling points avg (last 10, weighted) | Friendlies at 0.5x weight, qualifiers at 1.0x |
| Goals scored avg (last 10) | Separate neutral venue split |
| Goals conceded avg (last 10) | |
| Win / draw / loss rate (last 10) | |
| Clean sheet rate | |
| Failed to score rate | |
| Form trend (last 5 vs last 10) | Momentum signal |
| Time-decayed form | Exponential decay — reuse PL implementation |

**Reference implementation:**

```python
def calc_international_form(df, team, date, n=10, friendly_weight=0.5):
    """
    Wider window than PL (10 vs 6) + discount friendlies.
    neutral prior of 1.0 returned for teams with no history.
    """
    team_games = df[
        ((df['home_team'] == team) | (df['away_team'] == team)) &
        (df['date'] < date)
    ].tail(n)

    results = []
    for _, row in team_games.iterrows():
        is_friendly = row.get('tournament', '') == 'Friendly'
        weight = friendly_weight if is_friendly else 1.0
        if row['home_team'] == team:
            pts = (3 if row['home_score'] > row['away_score']
                   else 1 if row['home_score'] == row['away_score'] else 0)
        else:
            pts = (3 if row['away_score'] > row['home_score']
                   else 1 if row['home_score'] == row['away_score'] else 0)
        results.append(pts * weight)

    return np.mean(results) if results else 1.0  # neutral prior for no-data teams
```

### 3.2 Head-to-Head History

| Feature | Notes |
|---|---|
| H2H win rate (all time) | martj42 dataset goes to 1872 |
| H2H win rate (last 10 years) | More relevant than full history |
| H2H goal difference avg | |
| H2H competitive-only record | Strip out friendlies |
| Last meeting result | Recency signal |

### 3.3 ELO & Rankings

| Feature | Notes |
|---|---|
| Team ELO rating | Seed from eloratings.net, update after each match |
| ELO difference (team A − team B) | **Single most predictive feature in international football** |
| FIFA ranking | Noisier than ELO but widely used |
| FIFA ranking difference | |
| ELO momentum (6-month change) | |

### 3.4 Squad Strength *(New — no PL equivalent)*

| Feature | Notes |
|---|---|
| Avg club ELO of expected XI | PL/UCL players score higher |
| Avg club league tier of squad | Proxy for player quality |
| Star player availability flag | Top-5 rated players present? |
| Squad depth score | Quality of bench beyond XI |
| % of squad in top 5 leagues | England, Spain, Germany, Italy, France |
| Injury / suspension count | Requires squad news scraping or manual input |

### 3.5 Tournament Context *(New — no PL equivalent)*

| Feature | Notes |
|---|---|
| Tournament stage | Group / R32 / R16 / QF / SF / Final |
| Group game number (1, 2, 3) | Game 3 incentive structures differ significantly |
| Team A already qualified flag | Dead rubber risk |
| Team B already qualified flag | |
| Must-win flag | Team eliminated if they lose |
| Elimination pressure delta | Difference in stakes between the two sides |

**Reference implementation:**

```python
def get_stage_features(stage: str, team_a_qualified: bool, team_b_qualified: bool):
    return {
        'stage_group':             int(stage == 'group'),
        'stage_knockout':          int(stage != 'group'),
        'both_already_qualified':  int(team_a_qualified and team_b_qualified),
        'dead_rubber_risk':        int(team_a_qualified and team_b_qualified),
    }
```

### 3.6 Venue & Rest

| Feature | Notes |
|---|---|
| Host nation flag | USA / Mexico / Canada get home advantage boost |
| Continent advantage | CONCACAF teams more adapted to venues |
| Days rest since last match | Crucial in compressed knockout schedule |
| Travel distance to venue | Particularly relevant for non-Americas-based teams |
| Altitude flag | Mexico City games specifically |
| Climate similarity score | Team's home climate vs match venue climate |

### 3.7 Bookmaker Odds *(Carry over from PL)*

| Feature | Notes |
|---|---|
| Win / draw / loss implied probabilities | Normalise to remove bookmaker vig |
| Market confidence (spread width) | Tight odds = market is confident |
| Odds movement (open → close) | Sharp money signal |
| Market disagreement score | Where our model diverges strongly from the market |

### 3.8 Confederation & Historical Performance

| Feature | Notes |
|---|---|
| Confederation (UEFA / CONMEBOL / etc) | Structural quality signal |
| Historical WC performance | Avg round reached in last 4 tournaments |
| Defensive vs attacking style index | Goals per game ratio, historical |
| Penalty shootout record | Relevant from QF onward — feeds shootout sub-model |

### 3.9 Feature Priority Summary

| Priority | Features |
|---|---|
| **P0 — Must have** | ELO difference, bookmaker odds, rolling form (weighted), H2H record, squad strength proxy, days rest |
| **P1 — High value** | Tournament stage, qualification pressure flags, FIFA ranking delta, goals scored/conceded avgs, host nation flag |
| **P2 — Medium value** | Confederation, climate/altitude, form trend, top-5 league %, historical WC performance |
| **P3 — Nice to have** | Travel distance, penalty record, specific injury flags, correct score target |

---

## 4. Model Architecture

### 4.1 Ensemble Stack

Do not rely on a single classifier. Train four base models and stack them:

```
Base Models:
  ├── RandomForest          → robust on sparse tabular data
  ├── XGBoost / LightGBM   → best single model for this problem type
  ├── Logistic Regression   → fast, interpretable, calibration baseline
  └── Simple Neural Net     → optional; needs more data to shine

Meta-learner:
  └── Logistic Regression trained on base model outputs (stacking)
```

Stacking typically adds 1–2% accuracy over the best single base model.

### 4.2 Two Separate Models: Group Stage vs Knockout

These are genuinely different prediction problems and should be trained separately:

| Aspect | Group Stage | Knockout |
|---|---|---|
| Draw frequency | ~25% | ~20% (then penalties) |
| Incentive structure | 3-way group dynamics | Win or go home |
| Upset rate | Lower | Higher |
| Squad rotation | Common in game 3 | Rare |

### 4.3 Calibration

Accurate probabilities matter as much as correct outcome predictions.

- Apply **Platt scaling** or **isotonic regression** on top of each classifier
- Evaluate with **Brier score** and **log-loss** — not just raw accuracy
- Compare calibration curve against bookmaker implied probabilities (your benchmark)
- Track calibration separately for group stage vs knockout stage

### 4.4 Penalty Shootout Sub-Model

From QF onwards, ~25–30% of knockout games go to penalties. Ignoring this produces wrong survival probabilities.

Inputs to shootout model:
- Historical shootout record per team
- Goalkeeper save rate in shootouts (where available)
- Psychological pressure proxy (how team has performed in high-pressure moments)

Even a naive historical win rate prior beats ignoring it entirely.

### 4.5 Uncertainty Quantification

Output confidence intervals, not just point probabilities:

```
England vs Panama
Win probability: 78% ± 8%    ← wide = uncertain
France vs Brazil
Win probability: 52% ± 3%    ← tight = model confident it's a coin flip
```

Use bootstrap resampling or conformal prediction. Maps to existing HIGH / MED / LOW / TOSS tiers.

---

## 5. Calibration & Online Learning System

The model must recalibrate after each matchday. This is a two-layer system.

### 5.1 Layer 1 — ELO Updates (After Every Match)

Fastest feedback loop. Every result immediately updates team strength:

```python
def update_elo_after_match(team_a_elo, team_b_elo, result, k=32, upset_k_multiplier=1.5):
    expected_a = 1 / (1 + 10 ** ((team_b_elo - team_a_elo) / 400))
    actual_upset = abs(result - expected_a) > 0.4
    k_factor = k * upset_k_multiplier if actual_upset else k
    new_a = team_a_elo + k_factor * (result - expected_a)
    new_b = team_b_elo + k_factor * ((1 - result) - (1 - expected_a))
    return new_a, new_b
```

**Key insight:** Use a higher K-factor for upsets. When Morocco beats Spain, the model should update harder than for expected results.

### 5.2 Layer 2 — Bayesian Team Belief Updating

After each matchday, update belief distributions over each team's true strength:

- Teams with less prior data (Panama, Senegal) get wider uncertainty (sigma) → actual WC results update them faster
- Teams with rich history (Brazil, France) update more slowly — prior is trusted more
- `match_importance` weights: qualifier = 1.0, group game = 1.2, knockout = 1.5

### 5.3 Layer 3 — Calibration Layer Refit

After each full matchday, refit only the calibration layer — not the full model:

| Matches played | Strategy |
|---|---|
| < 8 matches | Trust pre-tournament model heavily (weight = 0.1) |
| 8–24 matches | Blend old and new (weight = 0.3) |
| 24+ matches (knockout stage) | Trust in-tournament data more (weight = 0.6) |

Retraining the full model on 8 matches would overfit. Refitting the probability mapping (calibration layer) is safe.

### 5.4 Layer 4 — Confidence Decay on Stale Predictions

```python
def get_prediction_confidence(base_confidence, matches_since_prediction, upsets_seen):
    time_decay = 0.95 ** matches_since_prediction
    upset_penalty = 0.9 ** upsets_seen   # each upset erodes prior confidence
    return base_confidence * time_decay * upset_penalty
```

If the tournament is upset-heavy (like 2022), confidence intervals auto-widen.

### 5.5 Model Health Tracking

Track these metrics after each matchday. If log-loss is increasing, the updating is making things worse:

| Metric | What it tells you |
|---|---|
| Log-loss | Primary calibration quality — should decrease over time |
| Brier score | Probability calibration |
| Accuracy | Raw correctness |
| vs Bookmaker | Are we beating the market? |
| Upset detection rate | Did we flag upsets before they happened? |

---

## 6. Upset Detection & Anomaly Handling

### 6.1 Two Types of Upset

Distinguishing these is critical — they require different model responses:

| Type | Definition | Model Response |
|---|---|---|
| **Type A — Lucky upset** | Favourite dominated on xG, lost to a fluke goal | Small ELO update, note variance, don't overreact |
| **Type B — Real upset** | Underdog actually outplayed the favourite on xG | Hard ELO update, recalibrate team strength significantly |

### 6.2 Classification Logic

```python
def classify_upset(expected_winner, actual_winner, home_xg, away_xg, home_odds, away_odds):
    underdog_won = actual_winner != expected_winner
    xg_favoured_underdog = (
        (actual_winner == 'away' and (home_xg - away_xg) < -0.3) or
        (actual_winner == 'home' and (home_xg - away_xg) > 0.3)
    )
    if not underdog_won:
        return "expected_result"
    if xg_favoured_underdog:
        return "real_upset"       # Update model strongly
    else:
        return "lucky_upset"      # Update model cautiously
```

### 6.3 Market Disagreement Flagging

Track where our model diverges strongly from bookmaker odds. Strong disagreement is either:
- An **edge** — our model has information the market doesn't
- An **error** — our model has missed something

Flag any prediction where our win probability differs from the market implied probability by > 10 percentage points. Log whether these divergences resolve in our favour over time.

---

## 7. Monte Carlo Tournament Simulator

### 7.1 Why This Matters

Single match prediction answers "who wins tonight?" Tournament simulation answers:
- What's England's probability of winning the tournament?
- What's the probability of an all-South American final?
- What's the expected number of group stage upsets?

### 7.2 How It Works

```
Run 10,000 simulated tournaments
Each simulation:
  → Use current match model to generate probabilities for every possible fixture
  → Sample outcomes from those probabilities
  → Advance teams through bracket
  → Record who wins each round

Output:
  → P(team reaches QF) for every team
  → P(team wins tournament) for every team
  → Expected number of upsets per round
  → Most likely final matchup
```

### 7.3 Simulation Updates

Re-run the full 10k simulation after every matchday with updated ELO and form features. Track how tournament winner probabilities shift after each round of results.

### 7.4 Penalty Shootout Integration

For QF, SF and Final simulations where a draw is the sampled outcome, invoke the shootout sub-model to determine the winner rather than assigning a coin flip.

---

## 8. Data Sources

| Source | What it provides | Auth required |
|---|---|---|
| `martj42/international-football` (GitHub) | All international results since 1872 — form, H2H, historical WC | None — free CSV |
| FBref / StatsBomb open data | xG for international matches | None — scraped |
| FPL API | (Not applicable for WC) | None |
| eloratings.net | International ELO starting values | None — scraped |
| The Odds API | Live and pre-match bookmaker odds | Free tier (500 req/month) — not yet activated |
| API-Football | Match data, squad info, live scores | Free tier (100 req/day) — not yet activated |
| FIFA / Wikipedia | Group stage draw, fixture schedule | None — scraped |

### Data Pipeline for Form Features

```
martj42 CSV (full history)
    ↓
Filter: last 4 years of competitive matches + all WC matches
    ↓
Weight: qualifiers 1.0x, friendlies 0.5x
    ↓
Rolling window: last 10 matches per team
    ↓
Time decay: exponential (reuse PL implementation)
    ↓
Feature matrix ready for model
```

---

## 9. Daily Pipeline

Run once per day during the tournament (suggested: 06:00 local time):

```
Step 1  Pull overnight match results
Step 2  Classify each result → expected / real upset / lucky upset
Step 3  Update ELO ratings for all teams that played
Step 4  Bayesian update of team belief distributions
Step 5  Refit calibration layer on all WC results accumulated so far
Step 6  Re-run Monte Carlo simulation (10,000 iterations)
Step 7  Generate updated predictions for today's matches
Step 8  Flag any predictions that shifted > 10% vs yesterday
Step 9  Output → updated match predictions + tournament winner odds + model health metrics
```

---

## 10. File Structure

```
wc_predictor/
│
├── README.md                        # Project overview and setup guide
├── PLAN.md                          # This file
├── requirements.txt                 # Python dependencies
├── config.py                        # API keys, paths, constants (gitignored)
├── config_template.py               # Safe version to commit
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── international_results.csv    # martj42 dataset (downloaded once, updated daily)
│   │   ├── wc_2026_fixtures.csv         # Full tournament fixture schedule
│   │   ├── wc_2026_squads.csv           # Squad data per team
│   │   └── elo_seed_values.csv          # Starting ELO from eloratings.net
│   │
│   ├── processed/
│   │   ├── features_pretournament.csv   # Feature matrix built before tournament starts
│   │   ├── features_live.csv            # Updated feature matrix during tournament
│   │   └── wc_results_live.csv          # Accumulates match results during tournament
│   │
│   └── cache/
│       └── odds_cache.json              # Cached bookmaker odds
│
├── models/
│   ├── base_rf.pkl                  # Random Forest base model
│   ├── base_xgb.pkl                 # XGBoost base model
│   ├── base_lr.pkl                  # Logistic Regression base model
│   ├── meta_learner.pkl             # Stacking meta-learner
│   ├── calibrator_group.pkl         # Calibration layer — group stage
│   ├── calibrator_knockout.pkl      # Calibration layer — knockout stage
│   ├── shootout_model.pkl           # Penalty shootout sub-model
│   └── elo_state.json               # Current ELO ratings for all 48 teams
│
├── src/
│   ├── data/
│   │   ├── fetch_results.py         # Pull martj42 dataset + live results
│   │   ├── fetch_odds.py            # The Odds API client (graceful without key)
│   │   ├── fetch_squads.py          # Squad data scraper
│   │   └── fetch_fixtures.py        # WC 2026 fixture schedule
│   │
│   ├── features/
│   │   ├── form_features.py         # Rolling form, time decay, friendly weighting
│   │   ├── h2h_features.py          # Head-to-head history features
│   │   ├── squad_features.py        # Squad strength, top-5 league %, availability
│   │   ├── tournament_features.py   # Stage, pressure flags, group dynamics
│   │   ├── venue_features.py        # Host nation, altitude, climate, rest days
│   │   ├── odds_features.py         # Implied probabilities, market disagreement
│   │   └── feature_pipeline.py      # Assembles all features into final matrix
│   │
│   ├── models/
│   │   ├── train.py                 # Pre-tournament training on historical WC data
│   │   ├── predict.py               # Generate predictions for given fixtures
│   │   ├── ensemble.py              # Stacking logic — base models + meta-learner
│   │   ├── calibrate.py             # Platt scaling / isotonic regression
│   │   └── shootout.py              # Penalty shootout sub-model
│   │
│   ├── updater/
│   │   ├── elo.py                   # ELO update after each match (reuse + adapt from PL)
│   │   ├── bayesian_updater.py      # Team belief distribution updating
│   │   ├── recalibrator.py          # Daily calibration layer refit
│   │   └── confidence_decay.py      # Staleness penalty on old predictions
│   │
│   ├── simulation/
│   │   ├── monte_carlo.py           # Full tournament simulation (10k runs)
│   │   ├── bracket.py               # Tournament bracket logic (group → knockout)
│   │   └── upset_classifier.py      # Real vs lucky upset detection
│   │
│   └── reporting/
│       ├── daily_report.py          # Daily prediction output + model health
│       ├── tournament_odds.py       # Round-by-round survival probabilities
│       └── performance_tracker.py   # Log-loss, Brier, vs bookmaker tracking
│
├── pipeline/
│   └── daily_run.py                 # Orchestrates the full daily pipeline (Steps 1–9)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb    # Explore martj42 dataset
│   ├── 02_feature_engineering.ipynb # Build and validate features
│   ├── 03_model_training.ipynb      # Train and evaluate base models
│   ├── 04_calibration.ipynb         # Calibration analysis
│   └── 05_simulation.ipynb          # Monte Carlo simulation testing
│
└── tests/
    ├── test_features.py
    ├── test_elo.py
    ├── test_upset_classifier.py
    └── test_monte_carlo.py
```

---

## 11. Build Roadmap

### Phase 1 — Foundation (Build First)
- [ ] Download and explore martj42 international results dataset
- [ ] Seed ELO ratings from eloratings.net for all 48 teams
- [ ] Build `form_features.py` — rolling form with friendly weighting
- [ ] Build `h2h_features.py` — head-to-head history features
- [ ] Build `feature_pipeline.py` — assemble full feature matrix
- [ ] Train base models on historical World Cup data (2010–2022)
- [ ] Validate with TimeSeriesSplit (train on 2010–2018, validate on 2022)

### Phase 2 — Tournament Context
- [ ] Build `tournament_features.py` — stage, pressure, group dynamics
- [ ] Build `venue_features.py` — host nation, altitude, rest days
- [ ] Build `squad_features.py` — squad strength proxy (top-5 league %)
- [ ] Add separate group stage vs knockout models
- [ ] Add calibration layer (Platt scaling)

### Phase 3 — Live Updating System
- [ ] Build `elo.py` updater with upset K-multiplier
- [ ] Build `bayesian_updater.py` — team belief distributions
- [ ] Build `recalibrator.py` — daily calibration refit
- [ ] Build `upset_classifier.py` — real vs lucky upset detection
- [ ] Build `confidence_decay.py` — staleness penalty

### Phase 4 — Simulation & Reporting
- [ ] Build `bracket.py` — tournament bracket logic
- [ ] Build `monte_carlo.py` — 10,000 tournament simulations
- [ ] Build `shootout.py` — penalty shootout sub-model
- [ ] Build `daily_report.py` — predictions + model health output
- [ ] Build `performance_tracker.py` — log-loss, Brier, vs bookmaker

### Phase 5 — Automation
- [ ] Build `daily_run.py` — full orchestration pipeline
- [ ] Add odds API integration (when key activated)
- [ ] Add squad news input (manual or scraped)
- [ ] Set up scheduled daily run

---

## 12. Temporal Validation Strategy

Training on historical WC data only gives you 4–5 tournaments (~250 matches). Extend this with qualifier data:

| Dataset | Period | Matches | Purpose |
|---|---|---|---|
| WC 2010, 2014, 2018 | Historical | ~192 matches | Training set |
| WC 2022 | 2022 | ~64 matches | Validation holdout |
| UEFA/CONMEBOL qualifiers 2023–2025 | 2023–2025 | ~500+ matches | Same player cohorts, more signal |
| WC 2026 (live) | June–July 2026 | 104 matches | Live test set |

**Key principle:** Never let future results leak into training features. `TimeSeriesSplit` from the PL model enforces this — use it identically here.

Backtesting on 2023–2025 qualifier results is valuable because the same squads that qualified are the ones playing the tournament — the closest proxy to in-tournament form.

---

## 13. Live Data Hooks *(Design Now, Build Later)*

Design the feature pipeline to accept optional live overrides from the start, even if in-play prediction is future-scoped. Adding in-play prediction later then requires no structural changes — just populating the fields.

| Live Input | Impact | How to handle |
|---|---|---|
| Red card (team, minute) | Massive win probability swing | Override team strength feature mid-match |
| Goal scored (team, minute) | Update running score state | Recalculate live win probability from score + xG |
| Injury substitution | Squad strength update | Flag star player absent mid-game |
| Tactical change (formation) | Defensive/attacking index shift | Optional — harder to automate |

**Implementation pattern — same pipeline for pre-match and in-play:**

```python
def build_feature_dict(match_context, live_overrides=None):
    """
    live_overrides is None for pre-match predictions.
    Populated for in-play predictions when that module is built.
    """
    features = build_base_features(match_context)

    if live_overrides:
        if 'red_card_home' in live_overrides:
            features['home_strength'] *= 0.85      # ~15% penalty per red card
        if 'current_score' in live_overrides:
            features['score_state'] = live_overrides['current_score']
        if 'star_player_off' in live_overrides:
            features['squad_strength_home'] *= 0.92

    return features
```

This keeps pre-match and in-play prediction on the same pipeline — no parallel codebases to maintain.

---

## 14. Accuracy Expectations

### Realistic Ceiling

World Cup prediction is harder than Premier League prediction:
- 48 teams, many rarely playing each other — sparse H2H data
- Massive squad depth variance (Brazil vs Panama)
- Single-elimination pressure amplifies variance and upsets
- National team form signals are noisier than club signals

| Metric | Realistic target | Bookmaker benchmark |
|---|---|---|
| Match outcome accuracy | 52–54% | ~55–57% |
| Log-loss | < 1.0 | ~0.95 (bookmakers) |
| Brier score | < 0.22 | ~0.20 (bookmakers) |

### What "Beating the Market" Means

Raw accuracy is almost impossible to beat consistently against bookmakers — they have more data, sharper models, and live betting signals.

The realistic edge is:
- **Better calibration on low-data teams** — bookmakers may misprice Morocco, Senegal, Ecuador
- **Upset detection** — flagging when xG signals a real underdog before results confirm it
- **Tournament simulation** — bookmakers price outright markets with margin; our simulation has no vig

### Key Principle

A model that says "70% home win" should be right ~70% of the time. Accuracy on that game isn't the right metric — calibration is.

---

*Built on top of the PL Predictor codebase by Cyril. Adapted from Mariana Antaya's original GitHub repositories.*  
*Last updated: June 2026*
