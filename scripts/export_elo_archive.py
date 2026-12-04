"""Export season-end, current and career-peak UMTennis Elo ratings."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from export_frontend_snapshot import PROJECT_ROOT, write_json
from tennis_ai.presentation import PlayerPresentationService
from tennis_ai.results_backfill import player_identity_key
from tennis_ai.state_engine import CurrentStateEngine, SUPPORTED_SURFACES


def export_archive(root: Path) -> dict:
    current = joblib.load(root / "models/current_state.joblib")
    replay = CurrentStateEngine(current.elo_config)
    history = pd.read_pickle(root / "data/processed/atp_model_data_1990_2026.pkl")
    backfill = pd.read_pickle(root / "data/processed/atp_backfill_2026_current.pkl")
    dimensions = ("Overall", *SUPPORTED_SURFACES)
    peaks = {dimension: {} for dimension in dimensions}
    seasons = {}

    def row(name, state):
        return [name, round(state.elo, 2), *(
            round(state.surface_elo[surface], 2) if state.surface_matches[surface] else None
            for surface in SUPPORTED_SURFACES
        )]

    def record(year, surface, *names):
        for name in names:
            player = replay.players[name]
            for dimension, rating in (("Overall", player.elo), (surface, player.surface_elo[surface])):
                previous = peaks[dimension].get(name)
                if previous is None or rating > previous[0]:
                    peaks[dimension][name] = (rating, year, player.elo)

    def season_snapshot(year):
        seasons[str(year)] = [row(name, state) for name, state in sorted(replay.players.items())
                              if state.last_season == year and state.matches]

    for year, matches in history.groupby(pd.to_datetime(history["tourney_date"]).dt.year, sort=True):
        replay.bootstrap(matches, on_match=record)
        season_snapshot(int(year))
    for year, matches in backfill.groupby(pd.to_datetime(backfill["played_at_utc"], utc=True).dt.year, sort=True):
        for match in matches.sort_values(["played_at_utc", "provider_match_id"]).itertuples(index=False):
            replay.apply_completed_match(match)
            if str(match.match_status).casefold() != "defaulted":
                record(int(year), str(match.surface), str(match.winner_name), str(match.loser_name))
        season_snapshot(int(year))

    # Keep one identity when source data includes an abbreviated alias.
    def unique(rows):
        preferred = {}
        for item in rows:
            key = player_identity_key(item[0])
            if key not in preferred or len(item[0]) > len(preferred[key][0]):
                preferred[key] = item
        return list(preferred.values())

    latest = PlayerPresentationService(root, current).elo_leaderboard()
    return {
        "stateAsOf": current.state_as_of.isoformat(),
        "divisor": current.elo_config.divisor,
        "current": unique(row(name, current.players[name]) for name in latest),
        "seasons": {year: unique(rows) for year, rows in seasons.items()},
        "peaks": {dimension: unique([name, round(rating, 2), year, round(overall, 2)]
                                    for name, (rating, year, overall) in values.items())
                  for dimension, values in peaks.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive = export_archive(PROJECT_ROOT)
    write_json(args.output, archive)
    print(f"Elo archive: {len(archive['seasons'])} seasons and {len(archive['current'])} current players")
