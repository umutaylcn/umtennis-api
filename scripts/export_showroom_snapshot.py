"""Export hypothetical fixtures scored against the real, latest local ATP state."""

from __future__ import annotations

import argparse
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from export_frontend_snapshot import PROJECT_ROOT, PredictionService, write_json
from tennis_ai.mock_fixtures import _known_profiles, _prefer
from tennis_ai.results_backfill import player_identity_key


SCENARIOS = (
    ("Carlos Alcaraz", "Jannik Sinner", "Cincinnati", "Hard", "R32"),
    ("Novak Djokovic", "Alexander Zverev", "Hamburg", "Clay", "QF"),
    ("Lorenzo Musetti", "Taylor Fritz", "Halle", "Grass", "SF"),
    ("Ben Shelton", "Daniil Medvedev", "Montreal", "Hard", "F"),
    ("Matteo Berrettini", "Cameron Norrie", "Wimbledon", "Grass", "R64"),
    ("Mariano Navone", "Daniel Altmaier", "Geneva", "Clay", "R16"),
)


def build_showroom_snapshot(service: PredictionService, now: datetime) -> dict:
    london = ZoneInfo("Europe/London")
    tomorrow = now.astimezone(london).date() + timedelta(days=1)
    start = pd.Timestamp(datetime.combine(tomorrow, time(12), tzinfo=london)).tz_convert("UTC")
    requested_names = {player for scenario in SCENARIOS for player in scenario[:2]}
    keys = {player_identity_key(name): name for name in service.state.players}
    names = {
        name: name if name in service.state.players else keys[player_identity_key(name)]
        for name in requested_names
    }
    profiles = _known_profiles(service.project_root, sorted(names.values()))
    matches = []
    for index, (left, right, tournament, surface, round_code) in enumerate(SCENARIOS, start=1):
        fixture = {
            "match_id": -index, "start_time_utc": start, "schedule_precision": "date_only",
            "tournament_name": tournament, "surface": surface, "round": round_code,
        }
        for side, display_name in (("p1", left), ("p2", right)):
            name = names[display_name]
            state = service.state.players[name]
            profile = profiles.get(name, {})
            fixture.update({
                f"{side}_display_name": display_name,
                f"{side}_historical_name": name,
                f"{side}_id": profile.get("id"),
                f"{side}_current_rank": _prefer(profile.get("ranking"), state.rank),
                f"{side}_current_rank_points": _prefer(profile.get("ranking_points"), state.rank_points),
                f"{side}_hand": _prefer(state.hand, profile.get("hand")),
                f"{side}_birthday": profile.get("birthday"),
            })
        prediction = service.fixture_prediction_payload(pd.Series(fixture))
        prediction["predicted_winner"] = left if prediction["p1_win_probability"] >= prediction["p2_win_probability"] else right
        matches.append(prediction)
    return {
        "state_as_of_utc": matches[0]["state_as_of_utc"],
        "scenario_date": tomorrow.isoformat(),
        "matches": matches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = build_showroom_snapshot(PredictionService(PROJECT_ROOT), datetime.now(ZoneInfo("UTC")))
    write_json(args.output, payload)
    print(f"Showroom: {len(payload['matches'])} hypothetical matches from state {payload['state_as_of_utc']}")


if __name__ == "__main__":
    main()
