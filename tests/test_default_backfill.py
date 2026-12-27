from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tennis_ai.results_backfill import load_completed_backfill, load_terminal_match_keys


class DefaultBackfillTests(unittest.TestCase):
    def setUp(self):
        self.source = pd.DataFrame([{
            "match_id": 199254,
            "date_timestamp": int(pd.Timestamp("2026-10-05T11:25:00Z").timestamp()),
            "tour_type": 1,
            "status": "FINISHED",
            "status_extra": "AWARDED",
            "winner_code": 1,
            "surface": "Hard",
            "tournament": "Beijing",
            "round": "Semi-finals",
            "home_name": "Novak Djokovic",
            "away_name": "Daniil Medvedev",
            "home_rank": 4,
            "away_rank": 10,
            "home_points": 5000,
            "away_points": 3500,
        }])
        self.names = pd.Series(["Novak Djokovic", "Daniil Medvedev"])

    def test_event_season_and_roland_garros_cutoff(self):
        for year, date, event in [(2027, "2026-12-31", "Brisbane"),
                                  (2027, "2027-06-06", "French Open"),
                                  (2026, "2026-06-08", "French Open")]:
            source = self.source.assign(season_year=year, tournament=event,
                                        date_timestamp=int(pd.Timestamp(date, tz="UTC").timestamp()))
            with patch("tennis_ai.results_backfill.pd.read_csv", return_value=source):
                result = load_completed_backfill("unused.csv", self.names)
            if year == 2026:
                self.assertTrue(result.empty)
            else:
                self.assertEqual(result.iloc[0].tourney_id, f"{year}-{event}")

    def test_default_with_official_winner_is_a_result_without_score_stats(self):
        for status in ("AWARDED", "DEFAULTED"):
            with self.subTest(status=status):
                self.source.loc[0, "status_extra"] = status
                with patch("tennis_ai.results_backfill.pd.read_csv", return_value=self.source):
                    result = load_completed_backfill("unused.csv", self.names)
                self.assertEqual(len(result), 1)
                self.assertEqual(result.iloc[0].winner_name, "Novak Djokovic")
                self.assertEqual(result.iloc[0].match_status, "defaulted")
                self.assertEqual(result.iloc[0].winner_sets, 0)
                self.assertEqual(result.iloc[0].winner_games, 0)

    def test_provider_ids_distinguish_blanch_and_wildcard_challenge_is_not_main_draw(self):
        source = pd.concat([
            self.source.assign(match_id=1, home_id=193768, home_name="Blanch Dar."),
            self.source.assign(match_id=2, home_id=636641, home_name="Blanch D."),
            self.source.assign(
                match_id=3, home_id=636641, home_name="Blanch D.", tournament="US Open ATP - WIC",
            ),
        ])
        with patch("tennis_ai.results_backfill.pd.read_csv", return_value=source):
            result = load_completed_backfill("unused.csv", self.names).set_index("provider_match_id")
        self.assertEqual(result["winner_name"].to_dict(), {1: "Darwin Blanch", 2: "Dali Blanch"})

    def test_default_without_official_winner_is_terminal_not_inferred(self):
        self.source.loc[0, "winner_code"] = 0
        with patch("tennis_ai.results_backfill.pd.read_csv", return_value=self.source):
            result = load_completed_backfill("unused.csv", self.names)
            terminal = load_terminal_match_keys("unused.csv", self.names)
        self.assertTrue(result.empty)
        self.assertEqual(len(terminal), 1)


if __name__ == "__main__":
    unittest.main()
