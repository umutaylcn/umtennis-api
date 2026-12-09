from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tennis_ai.live_data import is_pre_main_draw
from tennis_ai.player_matching import HistoricalPlayerMatcher, season_player_by_id
from tennis_ai.results_backfill import player_identity_key


class HistoricalPlayerMatcherTests(unittest.TestCase):
    def test_blanch_brothers_and_wildcard_challenge_remain_separate(self):
        matcher = HistoricalPlayerMatcher(["Blanch Dar.", "Darwin Blanch", "Dali Blanch"])
        self.assertEqual(matcher.match_surname_initial("Blanch Dar.")[0], "Darwin Blanch")
        self.assertEqual(season_player_by_id(193768), "Darwin Blanch")
        self.assertEqual(season_player_by_id(636641), "Dali Blanch")
        self.assertNotEqual(player_identity_key("Darwin Blanch"), player_identity_key("Dali Blanch"))
        self.assertTrue(is_pre_main_draw("US Open ATP - WIC", "2026-08-23"))
        self.assertFalse(is_pre_main_draw("US Open", "2026-09-01"))

    def test_short_surname_suffix_cannot_match_unrelated_player(self):
        matcher = HistoricalPlayerMatcher(["Jack Mingjie Lin"])
        self.assertIsNone(matcher.match_surname_initial("Dahlin M.")[0])

    def test_current_provider_abbreviations_resolve_to_canonical_players(self):
        matcher = HistoricalPlayerMatcher(
            ["Ben Shelton", "Bryan Shelton", "Jakub Mensik", "Jakub Menšík"]
        )

        self.assertEqual(matcher.match_surname_initial("Shelton B.")[0], "Ben Shelton")
        self.assertEqual(matcher.match_surname_initial("Mensik J.")[0], "Jakub Mensik")

    def test_short_name_maps_to_cached_full_identity(self):
        matcher = HistoricalPlayerMatcher(
            ["Cruz Hewitt", "Sebastian Gorzny", "Sebastian Baez"]
        )

        self.assertEqual(matcher.match_surname_initial("Hewitt C.")[0], "Cruz Hewitt")
        self.assertEqual(
            matcher.match_surname_initial("Gorzny S.")[0], "Sebastian Gorzny"
        )
        self.assertEqual(
            matcher.match_surname_initial("S. Baez")[0], "Sebastian Baez"
        )

    def test_abbreviated_history_cannot_capture_unrelated_short_name(self):
        matcher = HistoricalPlayerMatcher(["Sesko Z."])

        matched, _, status = matcher.match_surname_initial("Gorzny S.")

        self.assertIsNone(matched)
        self.assertEqual(status, "unresolved_short")

    def test_john_jeffrey_wolf_maps_to_historical_initials(self):
        matcher = HistoricalPlayerMatcher(["J J Wolf"])

        self.assertEqual(matcher.match("John Jeffrey Wolf")[0], "J J Wolf")
        self.assertEqual(matcher.match_surname_initial("Wolf J. J.")[0], "J J Wolf")

    def test_coleman_wong_variants_share_one_history(self):
        matcher = HistoricalPlayerMatcher(["Coleman Wong", "Chak Lam Coleman Wong"])

        self.assertEqual(matcher.match("Coleman Chak Lam Wong")[0], "Coleman Wong")
        self.assertEqual(matcher.match_surname_initial("Wong C.")[0], "Coleman Wong")


if __name__ == "__main__":
    unittest.main()
