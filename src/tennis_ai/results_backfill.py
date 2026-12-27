"""Convert the free current-season CSV into state-applicable main-tour updates."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .live_data import is_pre_main_draw, is_wildcard_challenge
from .player_matching import HistoricalPlayerMatcher, normalize_player_name, season_player_by_id


BACKFILL_START_UTC = pd.Timestamp("2026-06-08", tz="UTC")

ROUND_MAP = {
    "1/64-finals": "R128",
    "1/32-finals": "R64",
    "1/16-finals": "R32",
    "1/8-finals": "R16",
    "Quarter-finals": "QF",
    "Semi-finals": "SF",
    "Final": "F",
}

MASTERS_TOURNAMENTS = {"Montreal", "Cincinnati"}
GRAND_SLAMS = {"Wimbledon", "Australian Open", "French Open"}
NEXT_GEN_FINALS = {"Next Gen Finals", "Next Gen Finals - Reggio Calabria"}

DRAW_SIZE_MAP = {
    "Wimbledon": 128,
    "Australian Open": 128,
    "French Open": 128,
    "Montreal": 96,
    "Cincinnati": 96,
    "Washington": 48,
}

DEFAULT_RESULT_STATUSES = {"AWARDED", "DEFAULT", "DEFAULTED", "DISQUALIFIED", "DISQUALIFICATION", "DQ"}


def player_identity_key(name: object) -> str:
    """Normalize full names and provider abbreviations to surname + initials."""
    tokens = normalize_player_name(str(name)).split()
    if not tokens:
        return ""
    # The season CSV writes this name as "Bu Y." while the live feed uses
    # "Bu Yunchaokete"; both identify the same player within a match.
    if tokens == ["bu", "yunchaokete"]:
        return "bu:y"
    if tokens in (['adolfo', 'daniel', 'vallejo'], ['daniel', 'adolfo', 'vallejo']):
        return 'vallejo:d'
    if len(tokens) == 1:
        return tokens[0]
    if tokens == ["blanch", "dar"]:
        return "blanch:d"
    if tokens == ["dali", "blanch"]:
        return "blanch:dali"

    if len(tokens[-1]) == 1:
        initials: list[str] = []
        while tokens and len(tokens[-1]) == 1:
            initials.insert(0, tokens.pop())
        family = tokens[-1] if tokens else ""
        return f"{family}:{initials[0]}"

    if len(tokens[0]) == 1:
        initials = []
        while tokens and len(tokens[0]) == 1:
            initials.append(tokens.pop(0))
        family = tokens[-1] if tokens else ""
        return f"{family}:{initials[0]}"

    return f"{tokens[-1]}:{tokens[0][0]}"


def match_identity_key(row: object) -> tuple[str, str, frozenset[str], str]:
    """Provider-independent identity used to prevent cross-source duplicates."""
    played_at = pd.to_datetime(getattr(row, "played_at_utc"), utc=True)
    tournament = clean_tournament_name(
        getattr(row, "tourney_name", getattr(row, "tournament_name", ""))
    )
    return (
        played_at.date().isoformat(),
        tournament,
        frozenset(
            (
                player_identity_key(getattr(row, "winner_name")),
                player_identity_key(getattr(row, "loser_name")),
            )
        ),
        str(getattr(row, "round")),
    )


def match_identity_keys(frame: pd.DataFrame) -> set[tuple[str, str, frozenset[str], str]]:
    if frame.empty:
        return set()
    return {match_identity_key(row) for row in frame.itertuples(index=False)}


def clean_tournament_name(provider_name: str) -> str:
    name = str(provider_name).strip()
    if name.endswith(" ATP (indoor)"):
        name = name[:-len(" ATP (indoor)")]
    if name.endswith(" ATP"):
        name = name[:-4]
    aliases = {
        "London": "Queens Club",
        "Finals - Turin ATP - Play Offs (indoor)": "Finals - Turin",
        "Hertogenbosch": "s-Hertogenbosch",
        "Lyon (France)": "Lyon",
    }
    return aliases.get(name, name)


def tournament_level(tournament_name: str) -> str:
    if tournament_name in NEXT_GEN_FINALS:
        return "F"
    if tournament_name in GRAND_SLAMS:
        return "G"
    if tournament_name in MASTERS_TOURNAMENTS:
        return "M"
    return "A"


def tournament_draw_size(tournament_name: str) -> int:
    if tournament_name in NEXT_GEN_FINALS:
        return 8
    return DRAW_SIZE_MAP.get(tournament_name, 32)


def tournament_best_of(tournament_name: str) -> int:
    return 5 if tournament_name in GRAND_SLAMS | NEXT_GEN_FINALS else 3


def _match_name(short_name: str, matcher: HistoricalPlayerMatcher, player_id: object = None) -> tuple[str, str, float]:
    if verified := season_player_by_id(player_id):
        return verified, "verified_season_id", 1.0
    matched, score, status = matcher.match_surname_initial(short_name)
    if matched is not None:
        return matched, status, score
    # A new player can legitimately be absent from the historical snapshot.
    return str(short_name).strip(), status, score


def load_completed_backfill(
    csv_path: str | Path,
    historical_names: pd.Series,
) -> pd.DataFrame:
    schedule_path = Path(__file__).resolve().parents[2] / "data" / "manual" / "verified_schedule.json"
    verified_by_id = {}
    if schedule_path.exists():
        verified_by_id = {
            entry["csv_match_id"]: entry
            for entry in json.loads(schedule_path.read_text(encoding="utf-8")).get("fixtures", [])
            if "csv_match_id" in entry
        }
    source = pd.read_csv(csv_path, low_memory=False)
    source["played_at_utc"] = pd.to_datetime(
        source["date_timestamp"], unit="s", utc=True, errors="coerce"
    )
    source["normalized_status_extra"] = source["status_extra"].fillna("").astype(str).str.strip().str.upper()

    mask = (
        source["tour_type"].eq(1)
        & source["status"].eq("FINISHED")
        & source["normalized_status_extra"].isin({"FINISHED", "RETIRED", *DEFAULT_RESULT_STATUSES})
        & source["winner_code"].isin([1, 2])
        & source["surface"].str.casefold().isin(["hard", "clay", "grass"])
        & ~source["tournament"].str.contains("Qualification", case=False, na=False)
        & source["played_at_utc"].ge(BACKFILL_START_UTC)
        # Roland Garros 2026 is already part of the historical model input.
        & ~(source["played_at_utc"].dt.year.eq(2026)
            & source["tournament"].str.contains("French Open", case=False, na=False))
    )
    filtered = source.loc[mask].copy()
    filtered = filtered.loc[
        ~pd.Series(
            [is_pre_main_draw(name, played_at) for name, played_at in zip(
                filtered["tournament"], filtered["played_at_utc"]
            )],
            index=filtered.index, dtype=bool,
        )
    ].copy()
    matcher = HistoricalPlayerMatcher(historical_names)

    records: list[dict[str, object]] = []
    for row in filtered.itertuples(index=False):
        tournament = clean_tournament_name(row.tournament)
        home_name, home_status, home_score = _match_name(row.home_name, matcher, getattr(row, "home_id", None))
        away_name, away_status, away_score = _match_name(row.away_name, matcher, getattr(row, "away_id", None))
        round_code = ROUND_MAP.get(row.round)
        verified = verified_by_id.get(int(row.match_id))
        if verified and (
            clean_tournament_name(verified["tournament"]) == tournament
            and pd.Timestamp(verified["start_time_utc"]).date() == row.played_at_utc.date()
            and [player_identity_key(row.home_name), player_identity_key(row.away_name)]
            == [player_identity_key(name) for name in verified["players"]]
        ):
            home_name, away_name = verified["players"]
            home_status = away_status = "verified_schedule"
            home_score = away_score = 1.0
            round_code = verified["round"]

        if int(row.winner_code) == 1:
            winner_name, loser_name = home_name, away_name
            winner_prefix, loser_prefix = "home", "away"
        else:
            winner_name, loser_name = away_name, home_name
            winner_prefix, loser_prefix = "away", "home"

        is_defaulted = row.normalized_status_extra in DEFAULT_RESULT_STATUSES
        winner_sets, loser_sets, winner_games, loser_games = (
            (0, 0, 0, 0)
            if is_defaulted
            else _score_totals(row, winner_prefix, loser_prefix)
        )
        records.append(
            {
                "provider_match_id": int(row.match_id),
                "played_at_utc": row.played_at_utc,
                "tourney_id": f"{int(getattr(row, 'season_year', row.played_at_utc.year))}-{tournament}",
                "tourney_name": tournament,
                "tourney_level": tournament_level(tournament),
                "draw_size": tournament_draw_size(tournament),
                "surface": str(row.surface).title(),
                "round": round_code,
                "best_of": tournament_best_of(tournament),
                "winner_name": winner_name,
                "loser_name": loser_name,
                "winner_sets": winner_sets,
                "loser_sets": loser_sets,
                "winner_games": winner_games,
                "loser_games": loser_games,
                "winner_rank": getattr(row, f"{winner_prefix}_rank"),
                "loser_rank": getattr(row, f"{loser_prefix}_rank"),
                "winner_rank_points": getattr(row, f"{winner_prefix}_points"),
                "loser_rank_points": getattr(row, f"{loser_prefix}_points"),
                "match_status": (
                    "defaulted" if is_defaulted else
                    "retirement" if row.normalized_status_extra == "RETIRED" else "completed"
                ),
                "home_match_status": home_status,
                "away_match_status": away_status,
                "home_match_score": round(home_score, 4),
                "away_match_score": round(away_score, 4),
            }
        )

    result = pd.DataFrame(records)
    if result.empty:
        return result
    result = result[result["round"].notna()].copy()
    return result.sort_values(
        ["played_at_utc", "tourney_id", "round", "provider_match_id"]
    ).reset_index(drop=True)


def load_terminal_match_keys(
    csv_path: str | Path,
    historical_names: pd.Series,
) -> set[tuple[str, frozenset[str]]]:
    """Matches that are over but have no official result usable by the model."""
    source = pd.read_csv(csv_path, low_memory=False)
    source["played_at_utc"] = pd.to_datetime(
        source["date_timestamp"], unit="s", utc=True, errors="coerce"
    )
    source["normalized_status_extra"] = source["status_extra"].fillna("").astype(str).str.strip().str.upper()
    mask = (
        source["tour_type"].eq(1)
        & source["status"].eq("FINISHED")
        & source["normalized_status_extra"].isin(
            {"WALKOVER", "CANCELED", "CANCELLED"}
            | DEFAULT_RESULT_STATUSES
        )
        & (
            ~source["normalized_status_extra"].isin(DEFAULT_RESULT_STATUSES)
            | ~source["winner_code"].isin([1, 2])
        )
        & ~source["tournament"].str.contains("Qualification", case=False, na=False)
        & source["played_at_utc"].ge(BACKFILL_START_UTC)
    )
    matcher = HistoricalPlayerMatcher(historical_names)
    keys: set[tuple[str, frozenset[str]]] = set()
    for row in source.loc[mask].itertuples(index=False):
        if is_wildcard_challenge(row.tournament):
            continue
        home_name, _, _ = _match_name(row.home_name, matcher, getattr(row, "home_id", None))
        away_name, _, _ = _match_name(row.away_name, matcher, getattr(row, "away_id", None))
        keys.add(
            (
                clean_tournament_name(row.tournament),
                frozenset((home_name, away_name)),
            )
        )
    return keys


def _score_totals(row: object, winner_prefix: str, loser_prefix: str) -> tuple[int, int, int, int]:
    winner_sets = int(getattr(row, f"{winner_prefix}_set_score"))
    loser_sets = int(getattr(row, f"{loser_prefix}_set_score"))
    winner_games = 0
    loser_games = 0
    for set_number in range(1, 6):
        winner_value = getattr(row, f"{winner_prefix}_set_{set_number}_score")
        loser_value = getattr(row, f"{loser_prefix}_set_{set_number}_score")
        if pd.notna(winner_value) and pd.notna(loser_value):
            winner_games += int(winner_value)
            loser_games += int(loser_value)
    return winner_sets, loser_sets, winner_games, loser_games
