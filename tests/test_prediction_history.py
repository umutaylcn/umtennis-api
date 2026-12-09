from pathlib import Path
from datetime import datetime, timezone
import sys
import tempfile
from types import SimpleNamespace
import unittest

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tennis_ai.prediction_history import PredictionHistoryStore
from tennis_ai.api import PredictionService


class FakeState:
    state_as_of = pd.Timestamp("2026-09-10T00:00:00Z")

    def build_feature_row(self, fixture):
        return pd.DataFrame([{"p1_name": fixture.p1_display_name, "p2_name": fixture.p2_display_name}])


class FakePredictor:
    def predict_frame(self, frame):
        return {"p1_win_probability": 0.7, "p2_win_probability": 0.3, "predicted_winner": frame.iloc[0].p1_name, "confidence": 0.7}


class PredictionHistoryTests(unittest.TestCase):
    def test_known_round_replaces_unknown_round_before_start(self):
        fixture = pd.DataFrame([{"match_id": 216279, "start_time_utc": pd.Timestamp("2026-11-07T13:30:00Z"), "tournament_name": "Paris", "surface": "Hard", "round": "TBD", "p1_display_name": "Luca Van Assche", "p2_display_name": "Ben Shelton", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            state = FakeState()
            state.state_as_of = pd.Timestamp("2026-11-07T10:00:00Z")
            store.capture(fixture, state, FakePredictor(), now_utc=datetime(2026, 11, 7, 11, tzinfo=timezone.utc))
            fixture.loc[0, "round"] = "SF"
            stale_state = FakeState()
            stale_state.state_as_of = pd.Timestamp("2026-11-06T10:00:00Z")
            store.capture(fixture, stale_state, FakePredictor(), now_utc=datetime(2026, 11, 7, 12, tzinfo=timezone.utc))
            self.assertEqual(PredictionHistoryStore(store.path)._predictions["216279"]["round"], "SF")

    def test_round_reconciliation_requires_published_pre_match_evidence(self):
        fixture = pd.DataFrame([{"match_id": 216279, "start_time_utc": pd.Timestamp("2026-11-07T13:30:00Z"), "tournament_name": "Paris", "surface": "Hard", "round": "TBD", "p1_display_name": "Luca Van Assche", "p2_display_name": "Ben Shelton", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixture, FakeState(), FakePredictor(), now_utc=datetime(2026, 11, 7, 12, tzinfo=timezone.utc))
            snapshot = {"generated_at_utc": "2026-11-07T13:31:00Z", "matches": [{"match_id": 216279, "tournament_name": "Paris", "round": "SF", "p1_name": "Luca Van Assche", "p2_name": "Ben Shelton"}]}
            self.assertEqual(store.reconcile_pre_match_rounds(snapshot), 0)
            snapshot["generated_at_utc"] = "2026-11-07T12:19:59Z"
            self.assertEqual(store.reconcile_pre_match_rounds(snapshot), 1)
            self.assertEqual(PredictionHistoryStore(store.path)._predictions["216279"]["round"], "SF")

    def test_publication_guard_detects_round_not_saved_in_history(self):
        fixture = pd.DataFrame([{"match_id": 216279, "start_time_utc": pd.Timestamp("2026-11-07T13:30:00Z"), "tournament_name": "Paris", "surface": "Hard", "round": "TBD", "p1_display_name": "Luca Van Assche", "p2_display_name": "Ben Shelton", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixture, FakeState(), FakePredictor(), now_utc=datetime(2026, 11, 7, 11, tzinfo=timezone.utc))
            fixture.loc[0, "round"] = "SF"
            self.assertEqual(store.pending_round_mismatches(fixture, now_utc=datetime(2026, 11, 7, 12, tzinfo=timezone.utc)), [216279])
            store.capture(fixture, FakeState(), FakePredictor(), now_utc=datetime(2026, 11, 7, 12, tzinfo=timezone.utc))
            self.assertEqual(store.pending_round_mismatches(fixture, now_utc=datetime(2026, 11, 7, 12, tzinfo=timezone.utc)), [])

    def test_wrong_pending_player_identity_is_replaced_before_start(self):
        fixture = pd.DataFrame([{"match_id": 41, "start_time_utc": pd.Timestamp("2026-09-12T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Max Dahlin", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store._predictions["41"] = {"match_id": 41, "start_time_utc": "2026-09-12T12:00:00Z", "tournament_name": "US Open", "p1_name": "Player One", "p2_name": "Jack Mingjie Lin", "p1_win_probability": 0.5, "p2_win_probability": 0.5, "actual_winner": None}
            self.assertEqual(store.capture(fixture, FakeState(), FakePredictor(), now_utc=datetime(2026, 9, 11, 10, tzinfo=timezone.utc)), 1)
            self.assertEqual(store._predictions["41"]["p2_name"], "Max Dahlin")
            self.assertEqual(store._predictions["41"]["p1_win_probability"], 0.7)

    def test_provider_id_change_refreshes_one_pre_match_record(self):
        fixtures = pd.DataFrame([
            {"match_id": 101, "start_time_utc": pd.Timestamp("2026-09-12T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True},
            {"match_id": 202, "start_time_utc": pd.Timestamp("2026-09-12T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player Two", "p2_display_name": "Player One", "identities_resolved": True},
        ])

        class SwappedPredictor:
            def predict_frame(self, frame):
                return {"p1_win_probability": 0.35, "p2_win_probability": 0.65, "confidence": 0.65}

        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures.iloc[:1], FakeState(), FakePredictor(), now_utc=datetime(2026, 9, 11, 8, tzinfo=timezone.utc))
            newer_state = FakeState()
            newer_state.state_as_of = pd.Timestamp("2026-09-11T09:00:00Z")
            self.assertEqual(store.capture(fixtures.iloc[1:], newer_state, SwappedPredictor(), now_utc=datetime(2026, 9, 11, 10, tzinfo=timezone.utc)), 0)
            self.assertEqual(len(store._predictions), 1)
            self.assertEqual(store._predictions["101"]["p1_win_probability"], 0.65)

    def test_started_fixture_displays_last_captured_pre_match_probability(self):
        service = object.__new__(PredictionService)
        service.prediction_history = SimpleNamespace(record_for_fixture=lambda fixture: {
            "start_time_utc": "2026-09-12T12:00:00Z",
            "captured_at_utc": "2026-09-11T10:00:00Z",
            "state_as_of_utc": "2026-09-11T09:00:00Z",
            "p1_name": "Player One", "p2_name": "Player Two",
            "p1_win_probability": 0.6, "p2_win_probability": 0.4,
        })
        service.state = SimpleNamespace(build_feature_row=lambda fixture: self.fail("Model must not run after start"))
        fixture = pd.Series({"match_id": 41, "start_time_utc": pd.Timestamp("2026-09-12T12:00:00Z"), "p1_display_name": "Player One", "p2_display_name": "Player Two"})
        displayed = service._prediction_for_fixture(fixture)
        self.assertEqual(displayed["p1_win_probability"], 0.6)
        self.assertEqual(displayed["predicted_winner"], "Player One")

    def test_latest_pre_match_prediction_replaces_pending_pick_then_freezes(self):
        fixtures = pd.DataFrame([{"match_id": 41, "start_time_utc": pd.Timestamp("2026-09-12T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True}])

        class UpdatedPredictor:
            def predict_frame(self, frame):
                return {"p1_win_probability": 0.6, "p2_win_probability": 0.4, "confidence": 0.6}

        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 9, 11, 8, tzinfo=timezone.utc))
            newer_state = FakeState()
            newer_state.state_as_of = pd.Timestamp("2026-09-11T09:00:00Z")
            store.capture(fixtures, newer_state, UpdatedPredictor(), now_utc=datetime(2026, 9, 11, 10, tzinfo=timezone.utc))
            updated = PredictionHistoryStore(store.path)._predictions["41"]
            self.assertEqual(updated["p1_win_probability"], 0.6)
            self.assertEqual(updated["captured_at_utc"], "2026-09-11T10:00:00Z")
            self.assertEqual(updated["state_as_of_utc"], "2026-09-11T09:00:00Z")
            newer_state.state_as_of = pd.Timestamp("2026-09-12T11:00:00Z")
            store.capture(fixtures, newer_state, FakePredictor(), now_utc=datetime(2026, 9, 12, 13, tzinfo=timezone.utc))
            self.assertEqual(PredictionHistoryStore(store.path)._predictions["41"], updated)

    def test_brussels_csv_alias_finalizes_real_pre_match_prediction(self):
        fixture = pd.DataFrame([{"match_id": 208178, "start_time_utc": pd.Timestamp("2026-10-23T16:50:00Z"), "tournament_name": "Brussels", "surface": "Hard", "round": "QF", "p1_display_name": "Arthur Fils", "p2_display_name": "Alex Michelsen", "identities_resolved": True}])
        result = pd.DataFrame([{"provider_match_id": 334444, "played_at_utc": pd.Timestamp("2026-10-23T16:50:00Z"), "tourney_name": "Brussels ATP (indoor)", "winner_name": "Arthur Fils", "loser_name": "Alex Michelsen", "match_status": "completed", "winner_sets": 2, "loser_sets": 1}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(store.capture(fixture, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 23, 10, tzinfo=timezone.utc)), 1)
            self.assertEqual(store.finalize(result), 1)
            self.assertEqual(store.completed()[0]["actual_winner"], "Arthur Fils")

    def test_csv_and_live_ids_do_not_create_two_predictions(self):
        fixtures = pd.DataFrame([
            {"match_id": 101, "start_time_utc": pd.Timestamp("2026-10-24T15:00:00Z"), "tournament_name": "Brussels", "surface": "Hard", "round": "SF", "p1_display_name": "Arthur Fils", "p2_display_name": "Jan Lennard Struff", "identities_resolved": True},
            {"match_id": 202, "start_time_utc": pd.Timestamp("2026-10-24T15:00:00Z"), "tournament_name": "Brussels ATP (indoor)", "surface": "Hard", "round": "SF", "p1_display_name": "Jan Lennard Struff", "p2_display_name": "Arthur Fils", "identities_resolved": True},
        ])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 24, 10, tzinfo=timezone.utc)), 1)
            self.assertEqual(len(store._predictions), 1)

    def test_lyon_indoor_csv_result_matches_captured_lyon_prediction(self):
        fixtures = pd.DataFrame([{"match_id": 205325, "start_time_utc": pd.Timestamp("2026-10-19T13:00:00Z"), "tournament_name": "Lyon", "surface": "Hard", "round": "R32", "p1_display_name": "Jaime Faria", "p2_display_name": "Felix Balshaw", "identities_resolved": True}])
        result = pd.DataFrame([{"provider_match_id": 36353300, "played_at_utc": pd.Timestamp("2026-10-19T13:10:00Z"), "tourney_name": "Lyon ATP (indoor)", "winner_name": "Felix Balshaw", "loser_name": "Jaime Faria", "match_status": "completed", "winner_sets": 2, "loser_sets": 0}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 19, 0, tzinfo=timezone.utc)), 1)
            self.assertEqual(store.finalize(result), 1)
            self.assertEqual(store.completed()[0]["actual_winner"], "Felix Balshaw")

    def test_qualifying_window_cannot_be_captured_or_shown_in_previous(self):
        fixtures = pd.DataFrame([{"match_id": 205313, "start_time_utc": pd.Timestamp("2026-10-18T14:00:00Z"), "tournament_name": "Brussels", "surface": "hard", "round": None, "p1_display_name": "Martin Damm", "p2_display_name": "Andrea Guerrieri", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 17, 20, tzinfo=timezone.utc)), 0)
            store._predictions["205313"] = {"match_id": 205313, "start_time_utc": "2026-10-18T14:00:00Z", "captured_at_utc": "2026-10-17T20:00:00Z", "state_as_of_utc": "2026-10-16T10:00:00Z", "tournament_name": "Brussels", "surface": "Hard", "round": "nan", "p1_name": "Martin Damm", "p2_name": "Andrea Guerrieri", "p1_win_probability": 0.8, "p2_win_probability": 0.2, "actual_winner": "Andrea Guerrieri", "actual_loser": "Martin Damm", "match_status": "completed"}
            self.assertEqual(store.completed(), [])
            self.assertEqual(store.drop_pre_main_draw(), 1)
            self.assertEqual(store._predictions, {})

    def test_next_gen_is_excluded_from_capture_and_public_history(self):
        names = ("Next Gen Finals - Reggio Calabria ATP (indoor)", "Next Gen ATP Finals", "ATP Next-Gen Finals")
        start = pd.Timestamp("2026-12-09T18:30:00Z")
        before = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            for name in names:
                fixture = pd.DataFrame([{
                    "match_id": 99, "tournament_name": name, "start_time_utc": start,
                    "surface": "Hard", "round": "RR", "identities_resolved": True,
                    "p1_display_name": "Federico Cina", "p2_display_name": "Darwin Blanch",
                }])
                self.assertEqual(store.capture(fixture, FakeState(), FakePredictor(), now_utc=before), 0)
                self.assertEqual(store.capture(fixture.assign(tournament_name="Nitto ATP Finals"), FakeState(), FakePredictor(), now_utc=before), 1)
                record = store._predictions["99"]
                record.update(actual_winner="Federico Cina", actual_loser="Darwin Blanch", match_status="completed")
                self.assertEqual(len(store.completed()), 1)
                record["tournament_name"] = name
                self.assertEqual(store.completed(), [])
                self.assertIn("99", store._predictions)
                store._predictions.clear()

    def test_stockholm_qualifying_sf_is_not_previous_even_with_main_draw_round(self):
        fixtures = pd.DataFrame([{"match_id": 216281, "start_time_utc": pd.Timestamp("2026-11-07T10:10:00Z"), "tournament_name": "Stockholm", "surface": "Hard", "round": "SF", "p1_display_name": "Mika Brunold", "p2_display_name": "Borna Gojo", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 11, 7, 8, tzinfo=timezone.utc)), 0)
            store._predictions["216281"] = {"match_id": 216281, "start_time_utc": "2026-11-07T10:10:00Z", "captured_at_utc": "2026-11-07T08:00:00Z", "state_as_of_utc": "2026-11-06T00:00:00Z", "tournament_name": "Stockholm", "surface": "Hard", "round": "SF", "p1_name": "Mika Brunold", "p2_name": "Borna Gojo", "p1_win_probability": 0.6, "p2_win_probability": 0.4, "actual_winner": "Borna Gojo", "actual_loser": "Mika Brunold", "match_status": "completed"}
            self.assertEqual(store.completed(), [])
            self.assertEqual(store.drop_pre_main_draw(), 1)

    def test_capture_uses_display_side_not_historical_prediction_name(self):
        fixtures = pd.DataFrame([{"match_id": 21, "start_time_utc": pd.Timestamp("2026-09-11T12:00:00Z"), "tournament_name": "Laver Cup", "surface": "hard", "round": "DAY 1", "p1_display_name": "Jakub Menšik", "p2_display_name": "Brandon Nakashima", "identities_resolved": True}])

        class HistoricalNamePredictor:
            def predict_frame(self, frame):
                return {"p1_win_probability": 0.5264, "p2_win_probability": 0.4736, "predicted_winner": "Jakub Mensik", "confidence": 0.5264}

        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures, FakeState(), HistoricalNamePredictor(), now_utc=datetime(2026, 9, 11, 8, tzinfo=timezone.utc))
            record = store._predictions["21"]
            self.assertEqual(record["predicted_side"], "p1")
            self.assertEqual(record["predicted_winner"], "Jakub Menšik")

    def test_legacy_aliases_display_correct_player_and_confidence(self):
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            common = {"start_time_utc": "2026-09-11T12:00:00Z", "captured_at_utc": "2026-09-11T08:00:00Z", "state_as_of_utc": "2026-09-10T00:00:00Z", "tournament_name": "Test", "surface": "Hard", "round": "R32", "match_status": "completed"}
            store._predictions["22"] = {**common, "match_id": 22, "p1_name": "Coleman Chak Lam Wong", "p2_name": "Daniel Adolfo Vallejo", "p1_win_probability": 0.7352, "p2_win_probability": 0.2648, "confidence": 0.7352, "predicted_winner": "Coleman Wong", "actual_winner": "Coleman Wong", "actual_loser": "Adolfo Daniel Vallejo", "prediction_correct": True}
            store._predictions["23"] = {**common, "match_id": 23, "p1_name": "Yunchaokete Bu", "p2_name": "Michael Zheng", "p1_win_probability": 0.5939, "p2_win_probability": 0.4061, "confidence": 0.5939, "predicted_winner": "Bu Yunchaokete", "actual_winner": "Bu Yunchaokete", "actual_loser": "Michael Zheng", "prediction_correct": True}
            rows = {row["match_id"]: row for row in store.completed()}
            self.assertEqual(rows[22]["predicted_winner"], "Coleman Chak Lam Wong")
            self.assertEqual(rows[22]["actual_winner"], "Coleman Chak Lam Wong")
            self.assertEqual(rows[22]["predicted_side"], "p1")
            self.assertEqual(rows[22]["actual_side"], "p1")
            self.assertEqual(rows[22]["confidence"], 0.7352)
            self.assertEqual(rows[23]["predicted_winner"], "Yunchaokete Bu")
            self.assertTrue(rows[23]["prediction_correct"])

    def test_prediction_is_immutable_and_result_is_finalized(self):
        fixtures = pd.DataFrame([{"match_id": 12, "start_time_utc": pd.Timestamp("2026-09-11T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True}])
        results = pd.DataFrame([{"provider_match_id": 12, "winner_name": "Player Two", "loser_name": "Player One", "match_status": "completed", "winner_sets": 3, "loser_sets": 1}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            capture_time = datetime(2026, 9, 11, 8, tzinfo=timezone.utc)
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=capture_time), 1)
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=capture_time), 0)
            self.assertEqual(store.finalize(results), 1)
            row = PredictionHistoryStore(store.path).completed()[0]
            self.assertEqual(row["predicted_winner"], "Player One")
            self.assertEqual(row["actual_winner"], "Player Two")
            self.assertFalse(row["prediction_correct"])

    def test_authoritative_result_corrects_earlier_provider_winner(self):
        class RublevPredictor:
            def predict_frame(self, frame):
                return {"p1_win_probability": 0.21, "p2_win_probability": 0.79, "predicted_winner": "Andrey Rublev", "confidence": 0.79}

        fixtures = pd.DataFrame([{"match_id": 196491, "start_time_utc": pd.Timestamp("2026-09-28T09:30:00Z"), "tournament_name": "Hangzhou", "surface": "hard", "round": "SF", "p1_display_name": "Kyrian Jacquet", "p2_display_name": "Andrey Rublev", "identities_resolved": True}])
        tracked = pd.DataFrame([{"provider_match_id": 196491, "played_at_utc": pd.Timestamp("2026-09-28T09:30:00Z"), "tourney_name": "Hangzhou", "winner_name": "Kyrian Jacquet", "loser_name": "Andrey Rublev", "match_status": "completed", "winner_sets": 2, "loser_sets": 0}])
        official = pd.DataFrame([{"provider_match_id": 95981172, "played_at_utc": pd.Timestamp("2026-09-28T11:00:00Z"), "tourney_name": "Hangzhou", "winner_name": "Andrey Rublev", "loser_name": "Kyrian Jacquet", "match_status": "completed", "winner_sets": 2, "loser_sets": 0}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            capture_time = datetime(2026, 9, 28, 8, tzinfo=timezone.utc)
            self.assertEqual(store.capture(fixtures, FakeState(), RublevPredictor(), now_utc=capture_time), 1)
            self.assertEqual(store.finalize(tracked), 1)
            self.assertFalse(store.completed()[0]["prediction_correct"])
            self.assertEqual(store.finalize(official, reconcile_existing=True), 1)
            row = store.completed()[0]
            self.assertEqual(row["predicted_winner"], "Andrey Rublev")
            self.assertEqual(row["actual_winner"], "Andrey Rublev")
            self.assertTrue(row["prediction_correct"])
            self.assertEqual(row["captured_at_utc"], "2026-09-28T08:00:00Z")
            self.assertEqual(store.finalize(official, reconcile_existing=True), 0)

    def test_started_matches_are_not_captured_or_shown_as_previous_predictions(self):
        fixtures = pd.DataFrame([{"match_id": 13, "start_time_utc": pd.Timestamp("2026-09-11T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            self.assertEqual(
                store.capture(
                    fixtures, FakeState(), FakePredictor(),
                    now_utc=datetime(2026, 9, 11, 13, tzinfo=timezone.utc),
                ), 0,
            )
            store._predictions["13"] = {
                "match_id": 13,
                "start_time_utc": "2026-09-11T12:00:00Z",
                "captured_at_utc": "2026-09-11T13:00:00Z",
                "state_as_of_utc": "2026-09-10T00:00:00Z",
                "actual_winner": "Player One",
            }
            self.assertEqual(store.completed(), [])

    def test_hyphenated_name_and_postponed_date_keep_original_prediction(self):
        fixtures = pd.DataFrame([{"match_id": 199924, "start_time_utc": pd.Timestamp("2026-10-07T02:00:00Z"), "tournament_name": "Shanghai", "surface": "hard", "round": "R128", "p1_display_name": "Martin Landaluce", "p2_display_name": "Jan-Lennard Struff", "identities_resolved": True}])
        result = pd.DataFrame([{"provider_match_id": 60470111, "played_at_utc": pd.Timestamp("2026-10-08T09:35:00Z"), "tourney_name": "Shanghai", "winner_name": "Struff J-L.", "loser_name": "Martin Landaluce", "match_status": "completed", "winner_sets": 2, "loser_sets": 0}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 6, 11, tzinfo=timezone.utc))
            original = store._predictions["199924"].copy()
            self.assertEqual(store.finalize(result), 1)
            row = store.completed()[0]
            self.assertEqual(row["actual_winner"], "Jan-Lennard Struff")
            self.assertEqual(row["start_time_utc"], "2026-10-08T09:35:00Z")
            self.assertEqual(row["scheduled_start_time_utc"], "2026-10-07T02:00:00Z")
            self.assertEqual(row["p1_win_probability"], original["p1_win_probability"])
            self.assertEqual(row["captured_at_utc"], original["captured_at_utc"])

    def test_rescheduled_future_match_updates_only_start_time(self):
        fixtures = pd.DataFrame([{"match_id": 42, "start_time_utc": pd.Timestamp("2026-10-10T02:00:00Z"), "tournament_name": "Shanghai", "surface": "hard", "round": "R32", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            now = datetime(2026, 10, 8, 13, tzinfo=timezone.utc)
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=now), 1)
            original = store._predictions["42"].copy()
            fixtures.loc[0, "start_time_utc"] = pd.Timestamp("2026-10-09T09:00:00Z")
            self.assertEqual(store.capture(fixtures, FakeState(), FakePredictor(), now_utc=now), 0)
            updated = PredictionHistoryStore(store.path)._predictions["42"]
            self.assertEqual(updated["start_time_utc"], "2026-10-09T09:00:00Z")
            self.assertEqual(updated["p1_win_probability"], original["p1_win_probability"])
            self.assertEqual(updated["captured_at_utc"], original["captured_at_utc"])

    def test_completed_without_limit_returns_every_match(self):
        fixtures = pd.DataFrame([{"match_id": 1, "start_time_utc": pd.Timestamp("2026-09-11T12:00:00Z"), "tournament_name": "US Open", "surface": "hard", "round": "SF", "p1_display_name": "Player One", "p2_display_name": "Player Two", "identities_resolved": True}])
        results = pd.DataFrame([{"provider_match_id": 1, "played_at_utc": pd.Timestamp("2026-09-11T12:00:00Z"), "tourney_name": "US Open", "winner_name": "Player One", "loser_name": "Player Two", "match_status": "completed", "winner_sets": 2, "loser_sets": 0}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 9, 11, 8, tzinfo=timezone.utc))
            store.finalize(results)
            original = store._predictions["1"]
            for match_id in range(2, 128):
                store._predictions[str(match_id)] = {**original, "match_id": match_id}
            self.assertEqual(len(store.completed()), 127)
            self.assertEqual(len(store.completed(100)), 100)


    def test_defaulted_prediction_is_displayed_but_not_scored(self):
        fixtures = pd.DataFrame([{"match_id": 199254, "start_time_utc": pd.Timestamp("2026-10-05T11:25:00Z"), "tournament_name": "Beijing", "surface": "hard", "round": "SF", "p1_display_name": "Novak Djokovic", "p2_display_name": "Daniil Medvedev", "identities_resolved": True}])
        result = pd.DataFrame([{"provider_match_id": 199254, "played_at_utc": pd.Timestamp("2026-10-05T11:25:00Z"), "tourney_name": "Beijing", "winner_name": "Novak Djokovic", "loser_name": "Daniil Medvedev", "match_status": "defaulted", "winner_sets": 0, "loser_sets": 0}])
        with tempfile.TemporaryDirectory() as directory:
            store = PredictionHistoryStore(Path(directory) / "history.json")
            store.capture(fixtures, FakeState(), FakePredictor(), now_utc=datetime(2026, 10, 4, 8, tzinfo=timezone.utc))
            store.finalize(result)
            self.assertIsNone(store._predictions["199254"]["prediction_correct"])
            row = store.completed()[0]
            self.assertEqual(row["match_status"], "defaulted")
            self.assertIsNone(row["prediction_correct"])
            store._predictions["199254"]["prediction_correct"] = True
            self.assertIsNone(store.completed()[0]["prediction_correct"])


if __name__ == "__main__":
    unittest.main()
