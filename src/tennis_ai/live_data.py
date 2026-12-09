"""Free upcoming ATP fixture access through Live Tennis API."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import requests


API_BASE_URL = "https://api.livetennisapi.com/api/public/v1"

# The provider occasionally labels national wildcard playoffs as the related
# tour event.  Reject anything dated before the official main-draw start.
MAIN_DRAW_START_DATES: dict[tuple[str, int], date] = {
    ("US Open", 2026): date(2026, 8, 30),
    # The free fixture feed omits qualifying flags/rounds for these events.
    # Official schedules: japanopentennis.com/atp/en/about/tournament-fact-sheet/
    # and chinaopen.com/cn/contents/281/1551.html. Tokyo main draw starts
    # Sep 30; Beijing qualifying occupies Sep 28-29.
    ("Tokyo", 2026): date(2026, 9, 30),
    ("Beijing", 2026): date(2026, 9, 30),
    # ATP 2026 calendar lists all three indoor main draws from October 19.
    # The provider can omit qualifying flags and even label a qualifying final
    # as an ordinary ATP fixture before that date.
    ("Almaty", 2026): date(2026, 10, 19),
    ("Brussels", 2026): date(2026, 10, 19),
    ("Lyon", 2026): date(2026, 10, 19),
    ("Basel", 2026): date(2026, 10, 26),
    ("Vienna", 2026): date(2026, 10, 26),
    # Qualifying begins Nov 7; ATP lists the tour-level draw from Nov 8.
    ("Stockholm", 2026): date(2026, 11, 8),
}


# Team competitions are not part of the ATP tour-level dataset used to train
# UMTennis. The provider still returns them for ``tour=atp``.
EXCLUDED_TOURNAMENT_MARKERS = ("davis cup", "qualification", "qualifying")

_NEXT_GEN_FINALS = re.compile(r"\bnext[\s-]*gen(?:eration)?(?:[\s-]+atp)?[\s-]+finals?\b", re.IGNORECASE)


def is_excluded_prediction_event(tournament_name: object) -> bool:
    """Keep Next Gen's short-set format out of public predictions and accuracy."""
    return bool(_NEXT_GEN_FINALS.search(str(tournament_name)))


def is_wildcard_challenge(tournament_name: object) -> bool:
    return str(tournament_name).strip().casefold().endswith(" - wic")


def is_pre_main_draw(tournament_name: object, event_time: object) -> bool:
    """Reject a known qualifying-window match even when provider flags are missing."""
    if is_wildcard_challenge(tournament_name):
        return True
    try:
        event_day = date.fromisoformat(str(event_time)[:10])
    except ValueError:
        return False
    official_start = MAIN_DRAW_START_DATES.get((str(tournament_name), event_day.year))
    return official_start is not None and event_day < official_start


def lyon_main_draw_mislabel(fixture: dict[str, Any]) -> bool:
    """Recognize 2026 Lyon main-draw rows filed under the qualifying event.

    The provider supplies the main-draw round code and player pairing but
    labels these rows as qualification on clay. Keep real qualifying rows out.
    """
    return (
        fixture.get("tournament") == "Lyon (France) - Qualification"
        and str(fixture.get("event_date") or "")[:10] in {
            "2026-10-19", "2026-10-20", "2026-10-21", "2026-10-22",
            "2026-10-23", "2026-10-24", "2026-10-25",
        }
        and not bool(fixture.get("is_qualifying", False))
        and str(fixture.get("round") or "").startswith("ATP Lyon - ")
        and str(fixture.get("round_code") or "").upper()
        in {"R32", "R16", "QF", "SF", "F"}
    )


class TennisAPIError(RuntimeError):
    """Raised when the tennis provider returns an unsuccessful response."""


@dataclass(frozen=True)
class UpcomingMatch:
    match_id: int
    event_date: str | None
    start_time: str | None
    p1_id: int | None
    p1_name: str
    p2_id: int | None
    p2_name: str
    tournament_name: str
    surface: str | None
    round_name: str | None
    round_code: str | None
    status: str | None
    is_qualifying: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_api_key(env_path: str | Path | None = None) -> str:
    """Load the secret API key without exposing it in logs or errors."""
    load_dotenv(dotenv_path=env_path)
    api_key = os.getenv("LIVE_TENNIS_API_KEY", "").strip()
    if not api_key:
        raise TennisAPIError(
            "LIVE_TENNIS_API_KEY bulunamadı. Proje kökündeki .env dosyasına ekle."
        )
    return api_key


class LiveTennisClient:
    def __init__(
        self,
        api_key: str,
        *,
        timeout_seconds: float = 20,
        session: requests.Session | None = None,
    ) -> None:
        if not api_key.strip():
            raise ValueError("api_key boş olamaz")
        self._api_key = api_key.strip()
        self._timeout_seconds = timeout_seconds
        self._session = session or requests.Session()
        self._rate_limited = False
        self._request_budget: int | None = None
        self._requests_made = 0

    def set_request_budget(self, limit: int) -> None:
        """Cap quota-consuming calls made by this client during one update."""
        if limit < 0:
            raise ValueError("Request budget cannot be negative")
        self._request_budget = limit

    @property
    def remaining_request_budget(self) -> int | None:
        if self._request_budget is None:
            return None
        return max(0, self._request_budget - self._requests_made)

    @property
    def requests_made(self) -> int:
        return self._requests_made

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "LiveTennisClient":
        return cls(load_api_key(env_path))

    def _get(self, endpoint: str, **params: Any) -> dict[str, Any]:
        is_usage_check = endpoint.lstrip("/") == "usage"
        if self._rate_limited and not is_usage_check:
            raise TennisAPIError("API günlük veya dakikalık request limitine ulaştı")
        # The provider documents /usage as exempt, but this key's live counter
        # increments on those checks. Count every request conservatively.
        if self.remaining_request_budget == 0:
            raise TennisAPIError("Bu update için ayrılan API request bütçesi doldu")
        self._requests_made += 1
        headers = {"Authorization": f"Bearer {self._api_key}"}
        try:
            response = self._session.get(
                f"{API_BASE_URL}/{endpoint.lstrip('/')}",
                headers=headers,
                params=params,
                timeout=self._timeout_seconds,
            )
            if response.status_code == 429:
                self._rate_limited = True
                raise TennisAPIError("API günlük veya dakikalık request limitine ulaştı")
            response.raise_for_status()
            payload = response.json()
        except TennisAPIError:
            raise
        except (requests.RequestException, ValueError) as exc:
            raise TennisAPIError(f"Live Tennis API bağlantısı başarısız: {exc}") from exc

        if not isinstance(payload, dict):
            raise TennisAPIError("API beklenmeyen bir response döndürdü")
        if payload.get("error"):
            detail = payload.get("detail") or payload["error"]
            raise TennisAPIError(f"API isteği reddedildi: {detail}")
        return payload

    def get_upcoming_matches(self) -> list[UpcomingMatch]:
        """Return main-tour ATP singles fixtures, earliest first."""
        payload = self._get(
            "fixtures",
            tour="atp",
            draw="singles",
            limit=200,
            offset=0,
        )

        fixtures = payload.get("data", [])
        if not isinstance(fixtures, list):
            raise TennisAPIError("Fixtures response içindeki data bir liste değil")

        upcoming: list[UpcomingMatch] = []
        for fixture in fixtures:
            round_name = str(fixture.get("round") or "").strip()
            if bool(fixture.get("is_qualifying", False)) or "qual" in round_name.casefold():
                continue

            # The provider keeps cancelled and recently finished events in the
            # fixtures feed. Keep scheduled and in-progress matches on the site.
            status = str(fixture.get("status") or "").strip().casefold()
            if status not in {"scheduled", "live"}:
                continue

            mislabeled_lyon = lyon_main_draw_mislabel(fixture)
            tournament_name = "Lyon" if mislabeled_lyon else str(fixture.get("tournament") or "").strip()
            if any(
                marker in tournament_name.casefold()
                for marker in EXCLUDED_TOURNAMENT_MARKERS
            ):
                continue
            if is_pre_main_draw(tournament_name, fixture.get("event_date") or fixture.get("start_time")):
                continue

            p1_name = str(fixture.get("player1_name") or "").strip()
            p2_name = str(fixture.get("player2_name") or "").strip()
            if not p1_name or not p2_name:
                continue

            upcoming.append(
                UpcomingMatch(
                    # `id` is the fixture-row id. The match detail endpoint uses
                    # `match_id`; treating them as the same caused collisions with
                    # unrelated historical matches and silently blocked result sync.
                    match_id=int(fixture.get("match_id") or fixture["id"]),
                    event_date=fixture.get("event_date"),
                    start_time=fixture.get("start_time"),
                    p1_id=fixture.get("player1_id"),
                    p1_name=p1_name,
                    p2_id=fixture.get("player2_id"),
                    p2_name=p2_name,
                    tournament_name=tournament_name,
                    surface="Hard" if mislabeled_lyon else fixture.get("surface"),
                    round_name=round_name or None,
                    round_code=fixture.get("round_code"),
                    status=status,
                    is_qualifying=False,
                )
            )

        return upcoming

    def get_usage(self) -> dict[str, Any]:
        """Check quota usage; account for this call in the local budget."""
        return self._get("usage")

    def get_player(self, player_id: int) -> dict[str, Any]:
        """Return one resolved player profile (available on the free plan)."""
        return self._get(f"players/{player_id}")

    def get_match(self, match_id: int) -> dict[str, Any]:
        """Return one match throughout its lifecycle (available on the free plan)."""
        return self._get(f"matches/{int(match_id)}")
