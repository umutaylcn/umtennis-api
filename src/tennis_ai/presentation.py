"""Leakage-free player snapshots used by the match-detail presentation layer."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .season_files import current_csv, season_history

from .live_data import is_wildcard_challenge
from .player_matching import HistoricalPlayerMatcher, season_player_by_id
from .results_backfill import (
    ROUND_MAP,
    clean_tournament_name,
    match_identity_key,
    player_identity_key,
)
from .state_engine import CurrentStateEngine, SUPPORTED_SURFACES


STAT_COLUMNS = {
    "aces": "aces",
    "double_faults": "double_faults",
    "service_points_won_perc": "service_points_won_pct",
    "return_points_won_perc": "return_points_won_pct",
    "break_points_saved_perc": "break_points_saved_pct",
}

# The 2026 provider feed contains this shortened duplicate of Ben Shelton.
# Keep it available for historical matching, but never rank it as a second player.
LEADERBOARD_EXCLUDED_ALIASES = {"Shelton B.", "Blanch Dar."}
PRESENTATION_CACHE_VERSION = 5


class PlayerPresentationService:
    def __init__(
        self,
        project_root: Path,
        state: CurrentStateEngine,
        *,
        use_cache: bool = True,
    ) -> None:
        self.root = project_root
        self.state = state
        self._matches: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._elo_ranks: dict[str, int] = {}
        self._surface_ranks: dict[str, dict[str, int]] = {}
        self._active_names: set[str] = set()
        self._load(use_cache=use_cache)

    @property
    def cache_path(self) -> Path:
        return self.root / "data" / "cache" / "presentation_history.joblib"

    def _load_cache(self) -> bool:
        if not self.cache_path.exists():
            return False
        try:
            payload = joblib.load(self.cache_path)
            if payload.get("version") != PRESENTATION_CACHE_VERSION:
                return False
            self._matches = defaultdict(list, payload["matches"])
            self._active_names = set(payload["active_names"])
        except (AttributeError, EOFError, OSError, KeyError, TypeError, ValueError):
            return False
        self._active_names = {
            name for name in self._active_names if name in self.state.players
        }
        self._rebuild_rankings()
        return True

    def _save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.cache_path.with_suffix(".tmp")
        joblib.dump(
            {
                "version": PRESENTATION_CACHE_VERSION,
                "active_names": sorted(self._active_names),
                "matches": dict(self._matches),
            },
            temporary_path,
            compress=3,
        )
        temporary_path.replace(self.cache_path)

    def _rebuild_rankings(self) -> None:
        ranked_names = self._active_names - LEADERBOARD_EXCLUDED_ALIASES
        self._elo_ranks = self._rank(
            {name: self.state.players[name].elo for name in ranked_names}
        )
        self._surface_ranks = {
            surface: self._rank(
                {
                    name: self.state.players[name].surface_elo[surface]
                    for name in ranked_names
                }
            )
            for surface in SUPPORTED_SURFACES
        }

    def update_state(self, state: CurrentStateEngine) -> None:
        """Swap ratings without re-reading decades of immutable match history."""
        self.state = state
        backfill_path = self.root / "data" / "processed" / "atp_backfill_2026_current.pkl"
        if backfill_path.exists():
            backfill = pd.read_pickle(backfill_path)
            current_names = set(backfill["winner_name"].dropna().astype(str))
            current_names |= set(backfill["loser_name"].dropna().astype(str))
            self._active_names |= current_names
        self._active_names = {
            name for name in self._active_names if name in self.state.players
        }
        self._rebuild_rankings()

    @staticmethod
    def _percentage(numerator: Any, denominator: Any) -> float | None:
        numerator = pd.to_numeric(pd.Series([numerator]), errors="coerce").iloc[0]
        denominator = pd.to_numeric(pd.Series([denominator]), errors="coerce").iloc[0]
        if pd.isna(numerator) or pd.isna(denominator) or float(denominator) <= 0:
            return None
        return float(numerator) / float(denominator) * 100.0

    def _load_archive_history(self, active_names: set[str]) -> None:
        archive = (
            self.root
            / "tennis-sackmann-archive-main-aneeshers"
            / "tennis-sackmann-archive-main"
            / "atp"
        )
        columns = [
            "tourney_date", "match_num", "surface", "score",
            "winner_name", "loser_name", "w_ace", "l_ace", "w_df", "l_df",
            "w_svpt", "l_svpt", "w_1stWon", "l_1stWon", "w_2ndWon", "l_2ndWon",
            "w_bpSaved", "l_bpSaved", "w_bpFaced", "l_bpFaced",
        ]
        for path in sorted(archive.glob("atp_matches_[0-9][0-9][0-9][0-9].csv")):
            year = int(path.stem.rsplit("_", 1)[-1])
            if year < 1990 or year > 2025:
                continue
            source = pd.read_csv(path, usecols=columns, low_memory=False)
            source = source[
                source["surface"].isin(SUPPORTED_SURFACES)
                & (source["winner_name"].isin(active_names) | source["loser_name"].isin(active_names))
                & source["score"].notna()
                & ~source["score"].str.contains(r"RET|W/O|DEF", case=False, na=False)
            ].copy()
            source["played_at_utc"] = pd.to_datetime(
                source["tourney_date"].astype("Int64").astype(str),
                format="%Y%m%d",
                utc=True,
                errors="coerce",
            )
            for row in source.itertuples(index=False):
                sides = (
                    (
                        str(row.winner_name), str(row.loser_name), True,
                        row.w_ace, row.w_df, row.w_svpt, row.w_1stWon, row.w_2ndWon,
                        row.w_bpSaved, row.w_bpFaced,
                        row.l_svpt, row.l_1stWon, row.l_2ndWon,
                    ),
                    (
                        str(row.loser_name), str(row.winner_name), False,
                        row.l_ace, row.l_df, row.l_svpt, row.l_1stWon, row.l_2ndWon,
                        row.l_bpSaved, row.l_bpFaced,
                        row.w_svpt, row.w_1stWon, row.w_2ndWon,
                    ),
                )
                for (
                    name, opponent, won, aces, double_faults, service_points,
                    first_won, second_won, bp_saved, bp_faced,
                    opponent_service_points, opponent_first_won, opponent_second_won,
                ) in sides:
                    if name not in active_names:
                        continue
                    service_won = self._percentage(
                        pd.to_numeric(first_won, errors="coerce")
                        + pd.to_numeric(second_won, errors="coerce"),
                        service_points,
                    )
                    opponent_won = self._percentage(
                        pd.to_numeric(opponent_first_won, errors="coerce")
                        + pd.to_numeric(opponent_second_won, errors="coerce"),
                        opponent_service_points,
                    )
                    self._matches[name].append(
                        {
                            "played_at_utc": row.played_at_utc,
                            "sort_order": int(row.match_num) if pd.notna(row.match_num) else 0,
                            "surface": str(row.surface).title(),
                            "won": won,
                            "opponent": opponent,
                            "aces": aces,
                            "double_faults": double_faults,
                            "service_points_won_pct": service_won,
                            "return_points_won_pct": 100.0 - opponent_won if opponent_won is not None else None,
                            "break_points_saved_pct": self._percentage(bp_saved, bp_faced),
                        }
                    )

    @staticmethod
    def _csv_match_identity(
        row: Any,
        winner_name: str,
        loser_name: str,
    ) -> tuple[str, str, frozenset[str], str]:
        """Build the same provider-independent identity used by state backfills."""
        played_at = pd.to_datetime(row.played_at_utc, utc=True)
        return (
            played_at.date().isoformat(),
            clean_tournament_name(row.tournament),
            frozenset(
                (player_identity_key(winner_name), player_identity_key(loser_name))
            ),
            ROUND_MAP.get(str(row.round), str(row.round)),
        )

    def _append_backfill_only_history(
        self,
        backfill: pd.DataFrame,
        active_names: set[str],
        existing_keys: set[tuple[str, str, frozenset[str], str]],
        existing_provider_ids: set[int] | None = None,
        existing_time_pairs: set[tuple[pd.Timestamp, frozenset[str]]] | None = None,
    ) -> None:
        """Add tracked results missing from the season CSV without duplicating matches."""
        seen = set(existing_keys)
        provider_ids = existing_provider_ids or set()
        time_pairs = set(existing_time_pairs or set())
        for row in backfill.sort_values("played_at_utc").itertuples(index=False):
            neutral = str(getattr(row, "match_status", "completed")).casefold() == "defaulted"
            provider_id = getattr(row, "provider_match_id", None)
            if pd.notna(provider_id) and int(provider_id) in provider_ids:
                continue
            if str(row.surface).title() not in SUPPORTED_SURFACES:
                continue
            key = match_identity_key(row)
            time_pair = (
                pd.to_datetime(row.played_at_utc, utc=True),
                key[2],
            )
            if key in seen or time_pair in time_pairs:
                continue
            seen.add(key)
            time_pairs.add(time_pair)
            for name, opponent, won in (
                (str(row.winner_name), str(row.loser_name), None if neutral else True),
                (str(row.loser_name), str(row.winner_name), None if neutral else False),
            ):
                if name not in active_names:
                    continue
                record: dict[str, Any] = {
                    "played_at_utc": pd.to_datetime(row.played_at_utc, utc=True),
                    "sort_order": 0,
                    "surface": str(row.surface).title(),
                    "won": won,
                    "opponent": opponent,
                }
                # The tracker guarantees the result and score, but does not always
                # provide complete serve/return stats. Missing metrics are ignored
                # by the summary averages instead of fabricating values.
                for metric in STAT_COLUMNS.values():
                    record[metric] = None
                self._matches[name].append(record)

    def _load(self, *, use_cache: bool = True) -> None:
        if use_cache and self._load_cache():
            return
        active_index_path = (
            self.root / "data" / "processed" / "active_players_2026.json"
        )
        if active_index_path.exists():
            active_names = set(
                json.loads(active_index_path.read_text(encoding="utf-8"))
            )
        else:
            model_data = pd.read_pickle(
                self.root / "data" / "processed" / "atp_model_data_1990_2026.pkl"
            )
            current = model_data[model_data["source_year"].eq(2026)]
            active_names = set(current["p1_name"].dropna().astype(str)) | set(
                current["p2_name"].dropna().astype(str)
            )

        backfill_path = self.root / "data" / "processed" / "atp_backfill_2026_current.pkl"
        if backfill_path.exists():
            backfill = pd.read_pickle(backfill_path)
            active_names |= set(backfill["winner_name"].dropna().astype(str))
            active_names |= set(backfill["loser_name"].dropna().astype(str))

        csv_path = current_csv(self.root)
        current_match_keys: set[tuple[str, str, frozenset[str], str]] = set()
        current_provider_ids: set[int] = set()
        current_time_pairs: set[tuple[pd.Timestamp, frozenset[str]]] = set()
        if csv_path.exists():
            provider_players = pd.read_csv(
                csv_path,
                usecols=["tour_type", "home_name", "away_name"],
                low_memory=False,
            )
            provider_players = provider_players[provider_players["tour_type"].eq(1)]
            short_names = set(provider_players["home_name"].dropna().astype(str))
            short_names |= set(provider_players["away_name"].dropna().astype(str))
            state_matcher = HistoricalPlayerMatcher(set(self.state.players))
            active_names |= {
                matched
                for short_name in short_names
                if (matched := state_matcher.match_surname_initial(short_name)[0])
            }

        active_names = {name for name in active_names if name in self.state.players}
        self._active_names = active_names
        self._rebuild_rankings()

        self._load_archive_history(active_names)

        if csv_path.exists():
            source = season_history(self.root, low_memory=False)
            source["played_at_utc"] = pd.to_datetime(
                source["date_timestamp"], unit="s", utc=True, errors="coerce"
            )
            source = source[
                source["tour_type"].eq(1)
                & source["status"].eq("FINISHED")
                & source["status_extra"].isin(["FINISHED", "RETIRED"])
                & source["winner_code"].isin([1, 2])
                & ~source["tournament"].str.contains("Qualification", case=False, na=False)
                & ~source["tournament"].map(is_wildcard_challenge)
            ].copy()
            matcher = HistoricalPlayerMatcher(active_names)
            unique_names = set(source["home_name"].dropna().astype(str)) | set(
                source["away_name"].dropna().astype(str)
            )
            name_map = {
                short: matcher.match_surname_initial(short)[0] for short in unique_names
            }

            for row in source.sort_values("played_at_utc").itertuples(index=False):
                if pd.notna(row.match_id):
                    current_provider_ids.add(int(row.match_id))
                home_name = season_player_by_id(getattr(row, "home_id", None)) or name_map.get(str(row.home_name))
                away_name = season_player_by_id(getattr(row, "away_id", None)) or name_map.get(str(row.away_name))
                winner_name = home_name if int(row.winner_code) == 1 else away_name
                loser_name = away_name if int(row.winner_code) == 1 else home_name
                if winner_name and loser_name:
                    key = self._csv_match_identity(row, winner_name, loser_name)
                    current_match_keys.add(key)
                    current_time_pairs.add(
                        (pd.to_datetime(row.played_at_utc, utc=True), key[2])
                    )
                for side, opponent_side, won in (
                    ("home", "away", int(row.winner_code) == 1),
                    ("away", "home", int(row.winner_code) == 2),
                ):
                    name = home_name if side == "home" else away_name
                    opponent = away_name if side == "home" else home_name
                    if not name or name not in active_names:
                        continue
                    record: dict[str, Any] = {
                        "played_at_utc": row.played_at_utc,
                        "sort_order": 0,
                        "surface": str(row.surface).title(),
                        "won": bool(won),
                        "opponent": opponent,
                    }
                    is_retirement = str(row.status_extra).upper() == "RETIRED"
                    for source_name, target_name in STAT_COLUMNS.items():
                        # Retirement counts toward form, but partial performance
                        # metrics must not distort career averages.
                        record[target_name] = (
                            None if is_retirement else getattr(row, f"{side}_{source_name}")
                        )
                    self._matches[name].append(record)

        if backfill_path.exists():
            self._append_backfill_only_history(
                backfill,
                active_names,
                current_match_keys,
                current_provider_ids,
                current_time_pairs,
            )

        for history in self._matches.values():
            history.sort(
                key=lambda row: (row["played_at_utc"], row.get("sort_order", 0))
            )
        self._save_cache()

    @staticmethod
    def _rank(ratings: dict[str, float]) -> dict[str, int]:
        ordered = sorted(ratings, key=ratings.get, reverse=True)
        return {name: index + 1 for index, name in enumerate(ordered)}

    def elo_leaderboard(self) -> list[str]:
        """Return active players ordered by the current leakage-free Elo state."""
        return sorted(self._elo_ranks, key=self._elo_ranks.get)

    def elo_rank(self, name: str) -> int | None:
        """Return a player's current UMTennis Elo rank."""
        return self._elo_ranks.get(name)

    def player_snapshot(
        self,
        name: str,
        surface: str,
        match_time: Any,
        current_rank: Any,
    ) -> dict[str, Any]:
        player = self.state.players[name]
        cutoff = pd.Timestamp(match_time)
        history = [row for row in self._matches.get(name, []) if row["played_at_utc"] < cutoff]
        return {
            "atp_rank": int(current_rank) if pd.notna(current_rank) else None,
            "elo": round(player.elo),
            "elo_rank": self._elo_ranks.get(name),
            "surface_elo": round(player.surface_elo[surface]),
            "surface_elo_rank": self._surface_ranks.get(surface, {}).get(name),
            "last_5": self._summary(history[-5:]),
            "last_10": self._summary(history[-10:]),
            "surface_last_10": self._summary(
                [row for row in history if row["surface"] == surface][-10:]
            ),
            # Career-to-date only: the fixture cutoff keeps this leakage-free.
            "career": self._summary(history),
        }

    @staticmethod
    def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        matches = len(rows)
        wins = sum(row["won"] is True for row in rows)
        losses = sum(row["won"] is False for row in rows)
        decided = wins + losses
        result: dict[str, Any] = {
            "matches": matches,
            "wins": wins,
            "losses": losses,
            "form": "".join("N" if row["won"] is None else "W" if row["won"] else "L" for row in rows),
            "win_rate": round(wins / decided, 3) if decided else None,
        }
        for metric in STAT_COLUMNS.values():
            values = pd.to_numeric(
                pd.Series([row.get(metric) for row in rows]), errors="coerce"
            ).dropna()
            result[metric] = round(float(values.mean()), 1) if len(values) else None
        return result
