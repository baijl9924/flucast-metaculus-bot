"""Loader for cdcepi/FluSight-forecast-hub target datasets."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from flucast.data.cache import fetch_text

FLUSIGHT_HOSP_URL = (
    "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/"
    "main/target-data/target-hospital-admissions.csv"
)
FLUSIGHT_ED_URL = (
    "https://raw.githubusercontent.com/cdcepi/FluSight-forecast-hub/"
    "main/target-data/target-ed-visits-prop.csv"
)

LOCATION_ALIASES: dict[str, str] = {
    "us": "US",
    "usa": "US",
    "united states": "US",
    "va": "51",
    "virginia": "51",
}


def season_label_for_date(d: date) -> str:
    """Epidemiological flu season label starting October 1 (e.g., '2026-2027')."""
    if d.month >= 10:
        return f"{d.year}-{d.year + 1}"
    return f"{d.year - 1}-{d.year}"


def season_week_index(d: date) -> int:
    """0-based week index relative to the first Saturday on or after Sep 28 (~EW40)."""
    start_year = d.year if d.month >= 10 else d.year - 1
    anchor = date(start_year, 10, 1)
    # Align anchor to Saturday (weekday 5) nearest Oct 1
    days_to_sat = (5 - anchor.weekday()) % 7
    first_sat = anchor.toordinal() + days_to_sat
    if first_sat - anchor.toordinal() > 3:
        first_sat -= 7
    return (d.toordinal() - first_sat) // 7


@dataclass(frozen=True)
class WeeklyObservation:
    obs_date: date
    location: str
    location_name: str
    value: float
    weekly_rate: float


def parse_hospital_admissions_csv(csv_text: str) -> dict[str, list[WeeklyObservation]]:
    """Parse FluSight target-hospital-admissions.csv grouped by location FIPS/US."""
    by_loc: dict[str, list[WeeklyObservation]] = {}
    reader = csv.DictReader(io.StringIO(csv_text))
    for row in reader:
        val_raw = (row.get("value") or "").strip()
        rate_raw = (row.get("weekly_rate") or "").strip()
        if not val_raw or val_raw == "NA" or not rate_raw or rate_raw == "NA":
            continue
        dt = date.fromisoformat(row["date"].strip())
        loc = row["location"].strip()
        obs = WeeklyObservation(
            obs_date=dt,
            location=loc,
            location_name=row.get("location_name", loc).strip(),
            value=float(val_raw),
            weekly_rate=float(rate_raw),
        )
        by_loc.setdefault(loc, []).append(obs)
    for loc in by_loc:
        by_loc[loc].sort(key=lambda o: o.obs_date)
    return by_loc


def load_hospital_admissions(
    local_path: str | Path | None = None,
    ttl_seconds: int = 3600,
    use_cache: bool = True,
) -> dict[str, list[WeeklyObservation]]:
    """Load hospital admissions from local CSV file or live GitHub FluSight hub."""
    if local_path is not None:
        text = Path(local_path).read_text(encoding="utf-8")
    else:
        text = fetch_text(FLUSIGHT_HOSP_URL, ttl_seconds=ttl_seconds, use_cache=use_cache)
    return parse_hospital_admissions_csv(text)


def load_ed_visits_prop(
    ttl_seconds: int = 3600,
    use_cache: bool = True,
) -> dict[str, list[tuple[date, float]]]:
    """Load leading ED influenza visit proportion series per location."""
    text = fetch_text(FLUSIGHT_ED_URL, ttl_seconds=ttl_seconds, use_cache=use_cache)
    out: dict[str, list[tuple[date, float]]] = {}
    reader = csv.DictReader(io.StringIO(text))
    for row in reader:
        val_raw = (row.get("value") or "").strip()
        if not val_raw or val_raw == "NA":
            continue
        dt = date.fromisoformat(row["date"].strip())
        loc = row["location"].strip()
        out.setdefault(loc, []).append((dt, float(val_raw)))
    for loc in out:
        out[loc].sort(key=lambda x: x[0])
    return out


def resolve_location_code(label: str, available: dict[str, list[WeeklyObservation]]) -> str:
    """Resolve human region label (e.g. 'United States', 'Virginia') to FIPS/'US'."""
    key = label.strip().lower()
    if key in LOCATION_ALIASES and LOCATION_ALIASES[key] in available:
        return LOCATION_ALIASES[key]
    for code, obs in available.items():
        if obs and obs[0].location_name.lower() == key:
            return code
    raise KeyError(f"Unknown FluSight location label: {label!r}")
