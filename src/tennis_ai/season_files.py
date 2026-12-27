"""Canonical annual CSVs. The 2026 model/backfill boundary is fixed, the feed year is not."""
from pathlib import Path
import re

import pandas as pd


def season_files(root: str | Path) -> list[Path]:
    folder = Path(root) / "data" / "external"
    return sorted(
        p for p in folder.glob("*-atp-season.csv")
        if re.fullmatch(r"20[0-9]{2}-atp-season\.csv", p.name)
        and int(p.name[:4]) >= 2026 and p.is_file()
    )


def current_csv(root: str | Path) -> Path:
    seasons = season_files(root)
    return seasons[-1] if seasons else Path(root) / "data/external/2026-atp-season.csv"


def season_history(root: str | Path, **options) -> pd.DataFrame:
    """Preserve prior seasons for career statistics and audits of past predictions."""
    frames = [pd.read_csv(path, **options) for path in season_files(root)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
