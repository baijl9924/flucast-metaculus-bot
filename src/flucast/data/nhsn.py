"""Live CDC NHSN hospital respiratory data fetcher (data.cdc.gov/resource/ua7e-t2fy.json)."""

from __future__ import annotations

import json
import urllib.parse
from dataclasses import dataclass
from datetime import date

from flucast.data.cache import fetch_text

NHSN_API_URL = "https://data.cdc.gov/resource/ua7e-t2fy.json"

FIPS_TO_NHSN: dict[str, str] = {
    "US": "USA",
    "51": "VA",
}


@dataclass(frozen=True)
class NHSNWeekRecord:
    week_ending: date
    jurisdiction: str
    new_adm: float | None
    rate_per_100k: float | None
    pct_hospitals_reporting: float | None


def fetch_nhsn_series(
    jurisdiction: str = "USA",
    since: str = "2022-01-01",
    ttl_seconds: int = 3600,
    use_cache: bool = True,
) -> list[NHSNWeekRecord]:
    """Fetch weekly NHSN confirmed influenza new hospital admission rates and completeness."""
    params = {
        "jurisdiction": jurisdiction,
        "$select": (
            "weekendingdate,jurisdiction,totalconfflunewadm,"
            "totalconfflunewadmper100k,totalconfflunewadmperchosprep"
        ),
        "$where": f"weekendingdate >= '{since}'",
        "$order": "weekendingdate ASC",
        "$limit": "500",
    }
    url = f"{NHSN_API_URL}?{urllib.parse.urlencode(params)}"
    rows = json.loads(fetch_text(url, ttl_seconds=ttl_seconds, use_cache=use_cache))

    out: list[NHSNWeekRecord] = []
    for row in rows:
        dt = date.fromisoformat(row["weekendingdate"][:10])
        out.append(
            NHSNWeekRecord(
                week_ending=dt,
                jurisdiction=row.get("jurisdiction", jurisdiction),
                new_adm=_opt_float(row.get("totalconfflunewadm")),
                rate_per_100k=_opt_float(row.get("totalconfflunewadmper100k")),
                pct_hospitals_reporting=_opt_float(row.get("totalconfflunewadmperchosprep")),
            )
        )
    return out


def _opt_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def estimate_reporting_completeness_factor(
    nhsn_records: list[NHSNWeekRecord],
    target_date: date | None = None,
) -> tuple[float, float]:
    """Estimate (mean_multiplier, extra_sigma) from NHSN reporting completeness lag.

    When hospitals report below baseline (~87-90%), subsequent NHSN revisions have
    historically raised rates by ~0.5% per 1% completeness shortfall, with higher
    revision variance. Bounded conservatively to avoid over-adjusting.
    """
    valid = [r for r in nhsn_records if r.pct_hospitals_reporting is not None]
    if not valid:
        return 1.0, 0.0
    if target_date is not None:
        matched = [r for r in valid if r.week_ending == target_date]
        latest = matched[-1] if matched else valid[-1]
    else:
        latest = valid[-1]

    recent = [r.pct_hospitals_reporting for r in valid[-12:-1] if r.pct_hospitals_reporting and r.pct_hospitals_reporting > 50.0]
    baseline = sum(recent) / len(recent) if recent else 87.0
    rep = latest.pct_hospitals_reporting or baseline
    shortfall = max(0.0, baseline - rep)
    # 0.005 mean upward adjustment per percentage point below baseline, capped at +8%
    mult = min(1.0 + 0.005 * shortfall, 1.08)
    extra_sigma = min(0.008 * shortfall, 0.10)
    return mult, extra_sigma
