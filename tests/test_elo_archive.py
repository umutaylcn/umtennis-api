from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from export_elo_archive import archive_rows


class ArchiveIdentityTests(unittest.TestCase):
    def test_surname_and_initial_are_not_an_archive_identity(self):
        names = [
            "Ben Shelton", "Bryan Shelton", "Casper Ruud", "Christian Ruud",
            "Boris Becker", "Benjamin Becker", "Emilio Nava", "Eduardo Nava",
            "Jan Kodes Jr", "Juan Gisbert Jr", "G D Jones", "Greg Jones",
        ]
        for tail in ([1990, 1991, 2026], [1990, None, 1550, None]):
            rows = [[name, *tail] for name in names]
            self.assertEqual(archive_rows(iter(rows)), rows)

    def test_full_state_wins_over_provider_fragments_in_either_order(self):
        ben = ["Ben Shelton", 1924.75, 2026, 1924.75]
        bryan = ["Bryan Shelton", 1699.38, 1993, 1699.38]
        short = ["Shelton B.", 1500, 2026, 1500]
        for rows in ([short, bryan, ben], [ben, bryan, short]):
            self.assertCountEqual(archive_rows(rows), [ben, bryan])
        self.assertEqual(archive_rows([short])[0][0], "Ben Shelton")

    def test_unknown_abbreviations_remain_distinct(self):
        names = ["Alberto Martin", "Andres Martin", "Martin A."]
        rows = [[name, 1500, 2007, 1500] for name in names]
        self.assertEqual(archive_rows(rows), rows)

    def test_verified_spelling_variants_share_a_row(self):
        rows = [
            ["Chak Lam Coleman Wong", 1492], ["Coleman Wong", 1592],
            ["Bu Yunchaokete", 1581], ["Yunchaokete Bu", 1500],
            ["Ruud C.", 1500], ["Casper Ruud", 1970], ["Christian Ruud", 1745],
        ]
        self.assertCountEqual(archive_rows(rows), [rows[i] for i in (1, 2, 5, 6)])


if __name__ == "__main__":
    unittest.main()
