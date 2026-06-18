# config_template.py
# ─────────────────────────────────────────────────────────────
# Copy this file to config.py and fill in your API keys.
# config.py is gitignored — never commit it.
# ─────────────────────────────────────────────────────────────

import os
from pathlib import Path

# ── Project root ──────────────────────────────────────────────
ROOT_DIR      = Path(__file__).parent
DATA_DIR      = ROOT_DIR / "data"
RAW_DIR       = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR     = DATA_DIR / "cache"
MODELS_DIR    = ROOT_DIR / "models"
LOGS_DIR      = ROOT_DIR / "logs"

# ── API keys (leave empty string if not yet activated) ────────
FOOTBALL_DATA_ORG_KEY = ""   # https://www.football-data.org/client/register
API_FOOTBALL_KEY      = ""   # https://www.api-football.com/ (RapidAPI)
ODDSPAPI_KEY          = ""   # https://oddspapi.io/

# ── Feature flags (auto-disable if key missing) ───────────────
USE_ODDS_FEATURES  = bool(ODDSPAPI_KEY)
USE_XG_FEATURES    = bool(API_FOOTBALL_KEY)
USE_SQUAD_FEATURES = bool(API_FOOTBALL_KEY)

# ── Tournament identifiers ────────────────────────────────────
FOOTBALL_DATA_WC_CODE    = "WC"
API_FOOTBALL_WC_LEAGUE   = 1
API_FOOTBALL_WC_SEASON   = 2026

# ── ELO settings ─────────────────────────────────────────────
ELO_K_BASE           = 32
UPSET_K_MULTIPLIER   = 1.5    # larger update when result is surprising
UPSET_THRESHOLD      = 0.4    # |result - expected| threshold to flag upset

# ── Form settings ─────────────────────────────────────────────
FORM_WINDOW          = 10     # last N matches for rolling form
FRIENDLY_WEIGHT      = 0.4    # weight applied to friendly match results
FORM_DECAY_LAMBDA    = 0.1    # exponential decay rate for time-weighted form

# ── Tournament weights (for form feature match weighting) ─────
TOURNAMENT_WEIGHTS = {
    "FIFA World Cup":                  1.5,
    "UEFA Euro":                       1.3,
    "Copa América":                    1.3,
    "AFC Asian Cup":                   1.2,
    "Africa Cup of Nations":           1.2,
    "FIFA World Cup qualification":    1.0,
    "UEFA Nations League":             0.9,
    "CONCACAF Gold Cup":               0.9,
    "Friendly":                        0.4,
}

# ── Bayesian updater ──────────────────────────────────────────
MATCH_IMPORTANCE_GROUP    = 1.2
MATCH_IMPORTANCE_KNOCKOUT = 1.5
OBSERVATION_NOISE         = 0.3

# ── Calibration recalibrator ──────────────────────────────────
RECAL_WEIGHT_EARLY   = 0.1   # < 8 matches played
RECAL_WEIGHT_MID     = 0.3   # 8-24 matches played
RECAL_WEIGHT_LATE    = 0.6   # 24+ matches (knockout stage)

# ── Confidence decay ─────────────────────────────────────────
CONFIDENCE_DECAY_RATE = 0.95  # per match elapsed since prediction
UPSET_PENALTY_RATE    = 0.9   # per upset seen in tournament

# ── Monte Carlo ───────────────────────────────────────────────
N_SIMULATIONS = 10_000

# ── Odds / market disagreement ────────────────────────────────
MARKET_DISAGREEMENT_FLAG_THRESHOLD = 0.10  # flag if > 10pp diff from Pinnacle

# ── API rate limits (requests per second) ─────────────────────
FOOTBALL_DATA_ORG_RPS = 0.167  # 10/min → ~1 per 6s
API_FOOTBALL_RPS      = 0.05   # 100/day → conservative polling
ODDSPAPI_COOLDOWN     = 0.9    # ~0.88s cooldown between calls
