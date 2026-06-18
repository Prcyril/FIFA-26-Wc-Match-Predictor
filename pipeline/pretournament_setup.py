"""
pretournament_setup.py
──────────────────────
One-time setup script. Run this before the tournament starts.

Executes in order:
  Step 1  Download martj42 historical results + shootouts
  Step 2  Scrape ELO seed values from eloratings.net
  Step 3  Fetch WC 2026 fixtures + group assignments (football-data.org)
  Step 4  Fetch WC 2026 squad lists (API-Football)
  Step 5  Pull StatsBomb historical WC xG (2018, 2022)
  Step 6  Initialise ELO state file from seed values
  Step 7  Validate data (spot checks + missing value report)

Later steps (feature engineering, training) are separate:
  python -m src.features.feature_pipeline
  python -m src.models.train

Usage:
    python -m pipeline.pretournament_setup
    python -m pipeline.pretournament_setup --skip-squads   # if no API-Football key
    python -m pipeline.pretournament_setup --force         # force re-download all
"""

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from src.config_loader import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SEPARATOR = "─" * 60


def step(n: int, title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  Step {n}: {title}")
    print(SEPARATOR)


def check(condition: bool, msg: str) -> bool:
    icon = "✓" if condition else "✗"
    print(f"  {icon}  {msg}")
    return condition


def run_setup(force: bool = False, skip_squads: bool = False, skip_xg: bool = False) -> None:
    errors: list[str] = []

    # ── Step 1: Historical results ────────────────────────────────────────────
    step(1, "Download martj42 international results + shootouts")
    try:
        from src.data.fetch_results import fetch_results, fetch_shootouts
        results   = fetch_results(force=force)
        shootouts = fetch_shootouts(force=force)
        check(len(results) > 40000, f"Results loaded: {len(results):,} matches")
        check(len(shootouts) > 200,  f"Shootouts loaded: {len(shootouts):,} records")
    except Exception as e:
        msg = f"Step 1 failed: {e}"
        logger.error(msg)
        errors.append(msg)

    # ── Step 2: ELO seed values ───────────────────────────────────────────────
    step(2, "Scrape ELO seed values from eloratings.net")
    try:
        from src.data.fetch_elo_seed import fetch_elo_seed
        elo_ratings = fetch_elo_seed(force=force)
        check(len(elo_ratings) >= 48,  f"ELO ratings: {len(elo_ratings)} teams")
        top_team = max(elo_ratings, key=elo_ratings.get)
        check(True, f"Top-rated team: {top_team} ({elo_ratings[top_team]})")
    except Exception as e:
        msg = f"Step 2 failed: {e}"
        logger.error(msg)
        errors.append(msg)
        elo_ratings = {}

    # ── Step 3: WC 2026 fixtures ──────────────────────────────────────────────
    step(3, "Fetch WC 2026 fixtures + group assignments")
    if not config.FOOTBALL_DATA_ORG_KEY:
        print("  ⚠  FOOTBALL_DATA_ORG_KEY not set — using cached fixtures if available")
    try:
        from src.data.fetch_fixtures import fetch_fixtures, fetch_groups, parse_fixtures
        fixtures_raw = fetch_fixtures(force=force)
        groups_raw   = fetch_groups(force=force)

        if fixtures_raw:
            all_fixtures = parse_fixtures(fixtures_raw)
            check(len(all_fixtures) > 0, f"Fixtures loaded: {len(all_fixtures)}")
        else:
            print("  ⚠  No fixture data — register at football-data.org for a free key")

        if groups_raw:
            n_teams = len(groups_raw.get("teams", []))
            check(n_teams > 0, f"Group assignments: {n_teams} teams")
    except Exception as e:
        msg = f"Step 3 failed: {e}"
        logger.error(msg)
        errors.append(msg)

    # ── Step 4: Squad lists ───────────────────────────────────────────────────
    step(4, "Fetch WC 2026 squad lists (API-Football)")
    if skip_squads:
        print("  ⏭  Skipped (--skip-squads flag)")
    elif not config.API_FOOTBALL_KEY:
        print("  ⚠  API_FOOTBALL_KEY not set — squad features will use neutral priors")
    else:
        try:
            from src.data.fetch_squads import fetch_squads
            squad_data = fetch_squads(force=force)
            squads = squad_data.get("squads", {})
            check(len(squads) > 0, f"Squads loaded: {len(squads)} teams, {squad_data.get('_total_players', 0)} players")
        except Exception as e:
            msg = f"Step 4 failed: {e}"
            logger.error(msg)
            errors.append(msg)

    # ── Step 5: StatsBomb historical xG ───────────────────────────────────────
    step(5, "Pull StatsBomb historical WC xG (2018, 2022)")
    if skip_xg:
        print("  ⏭  Skipped (--skip-xg flag)")
    else:
        try:
            from src.data.fetch_xg import fetch_statsbomb_xg
            xg_records = fetch_statsbomb_xg(force=force)
            check(len(xg_records) > 100, f"StatsBomb xG records: {len(xg_records)} matches")
        except Exception as e:
            msg = f"Step 5 failed: {e}"
            logger.error(msg)
            errors.append(msg)

    # ── Step 6: Initialise ELO state file ────────────────────────────────────
    step(6, "Initialise live ELO state file")
    try:
        from src.data.team_names import get_all_wc_2026_teams
        wc_teams = get_all_wc_2026_teams()

        elo_state = {}
        for team in wc_teams:
            elo_state[team] = elo_ratings.get(team, 1750)

        elo_state_path = Path(config.PROCESSED_DIR) / "elo_state.json"
        elo_state_path.parent.mkdir(parents=True, exist_ok=True)
        elo_state_path.write_text(json.dumps(elo_state, indent=2, ensure_ascii=False))

        missing = [t for t in wc_teams if elo_ratings.get(t) is None]
        check(len(missing) == 0, f"ELO state initialised for {len(wc_teams)} WC teams")
        if missing:
            print(f"  ⚠  Using neutral prior (1750) for: {missing}")

        # Initialise empty team beliefs file
        beliefs = {
            team: {"mu": elo_ratings.get(team, 1750) / 1000, "sigma": 0.3}
            for team in wc_teams
        }
        beliefs_path = Path(config.PROCESSED_DIR) / "team_beliefs.json"
        beliefs_path.write_text(json.dumps(beliefs, indent=2, ensure_ascii=False))
        check(True, f"Team belief distributions initialised")

    except Exception as e:
        msg = f"Step 6 failed: {e}"
        logger.error(msg)
        errors.append(msg)

    # ── Step 7: Validation summary ────────────────────────────────────────────
    step(7, "Validation summary")

    data_files = {
        "data/raw/international_results.csv": "Historical results",
        "data/raw/shootout_results.csv":      "Shootout records",
        "data/raw/elo_seed_values.csv":       "ELO seed values",
        "data/raw/venue_metadata.json":       "Venue metadata",
        "data/processed/elo_state.json":      "Live ELO state",
        "data/processed/team_beliefs.json":   "Team beliefs",
    }

    for rel_path, label in data_files.items():
        full_path = ROOT / rel_path
        exists = full_path.exists()
        size   = f"{full_path.stat().st_size / 1024:.1f} KB" if exists else "missing"
        check(exists, f"{label}: {size}")

    print(f"\n{SEPARATOR}")
    if errors:
        print(f"  Setup completed with {len(errors)} error(s):")
        for e in errors:
            print(f"    ✗ {e}")
        print(f"\n  Next steps:")
        print(f"    → Register free API keys (see ARCHITECTURE.md §10)")
        print(f"    → Re-run: python -m pipeline.pretournament_setup")
    else:
        print(f"  ✓ Pre-tournament setup complete!")
        print(f"\n  Next steps:")
        print(f"    1. python -m src.features.feature_pipeline   # build feature matrix")
        print(f"    2. python -m src.models.train                # train models")
        print(f"    3. python -m pipeline.backfill               # validate on WC 2022")
        print(f"    4. python -m pipeline.daily_run --dry-run    # test daily pipeline")
    print(SEPARATOR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-time WC 2026 predictor setup")
    parser.add_argument("--force",        action="store_true", help="Force re-download all data")
    parser.add_argument("--skip-squads",  action="store_true", help="Skip squad fetch (no API-Football key)")
    parser.add_argument("--skip-xg",      action="store_true", help="Skip StatsBomb xG fetch")
    args = parser.parse_args()

    run_setup(
        force=args.force,
        skip_squads=args.skip_squads,
        skip_xg=args.skip_xg,
    )
