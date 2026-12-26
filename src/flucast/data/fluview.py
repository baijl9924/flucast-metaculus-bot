"""Live CDC FluView weekly surveillance HTML parser and CMU Delphi ILINet fetcher."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date

from flucast.data.cache import fetch_text

FLUVIEW_PAGE_TEMPLATE = "https://www.cdc.gov/fluview/surveillance/{year}-week-{week:02d}.html"
DELPHI_FLUVIEW_URL = "https://api.delphi.cmu.edu/epidata/fluview/"


@dataclass(frozen=True)
class FluViewReport:
    year: int
    week: int
    url: str
    cumulative_h1n1: int | None
    cumulative_h3n2: int | None
    cumulative_subtyped_a: int | None
    cumulative_b: int | None
    preliminary_severity_overall: str | None
    preliminary_severity_older_adults: str | None


@dataclass(frozen=True)
class ILINetPoint:
    epiweek: int
    wili: float
    ili: float
    release_date: str


def parse_fluview_html(html: str, year: int, week: int, url: str) -> FluViewReport:
    """Extract cumulative public health lab A(H1N1)pdm09/H3N2/B counts and severity."""
    txt = re.sub(r"<[^>]+>", " ", html)
    txt = txt.replace("&nbsp;", " ").replace("&lt;", "<").replace("&ge;", ">=").replace("&dagger;", "")
    txt = re.sub(r"\s+", " ", txt)

    h1n1 = _extract_cumulative_count(txt, r"\(H1N1\)pdm09")
    h3n2 = _extract_cumulative_count(txt, r"\bH3N2\b(?!v)")
    subtyped_a = _extract_cumulative_count(txt, r"Subtyping performed")
    flu_b = _extract_cumulative_count(txt, r"Influenza B")

    sev_overall = None
    sev_older = None
    m_ov = re.search(
        r"classified the severity of influenza activity[^.]{0,120}\bas\s+(low|moderate|high|very high)\s+overall",
        txt,
        re.IGNORECASE,
    )
    if m_ov:
        sev_overall = m_ov.group(1).lower()
    m_old = re.search(
        r"older adults[^.]{0,80}\bclassified as\s+(low|moderate|high|very high)",
        txt,
        re.IGNORECASE,
    )
    if m_old:
        sev_older = m_old.group(1).lower()

    return FluViewReport(
        year=year,
        week=week,
        url=url,
        cumulative_h1n1=h1n1,
        cumulative_h3n2=h3n2,
        cumulative_subtyped_a=subtyped_a,
        cumulative_b=flu_b,
        preliminary_severity_overall=sev_overall,
        preliminary_severity_older_adults=sev_older,
    )


def _extract_cumulative_count(text: str, label_pattern: str) -> int | None:
    """Match rows shaped like: '<label> <wk_count> (<wk_pct>%) <cum_count> (<cum_pct>%)'."""
    pat = rf"{label_pattern}\s+([\d,]+)\s*\([^)]+\)\s+([\d,]+)\s*\([^)]+\)"
    m = re.search(pat, text)
    if not m:
        return None
    try:
        return int(m.group(2).replace(",", ""))
    except ValueError:
        return None


def fetch_latest_fluview_report(
    as_of: date | None = None,
    ttl_seconds: int = 10800,
    use_cache: bool = True,
) -> FluViewReport | None:
    """Probe backward from the current ISO week to locate the latest published CDC FluView."""
    ref = as_of or date.today()
    iso_year, iso_week, _ = ref.isocalendar()
    candidates: list[tuple[int, int]] = []
    y, w = iso_year, iso_week
    for _ in range(8):
        candidates.append((y, w))
        w -= 1
        if w < 1:
            y -= 1
            w = 52

    for cy, cw in candidates:
        url = FLUVIEW_PAGE_TEMPLATE.format(year=cy, week=cw)
        try:
            html = fetch_text(url, ttl_seconds=ttl_seconds, retries=1, use_cache=use_cache)
        except Exception:
            continue
        if "Results of tests from Public Health Laboratories" in html or "pdm09" in html:
            report = parse_fluview_html(html, cy, cw, url)
            if report.cumulative_h1n1 is not None or report.preliminary_severity_overall is not None:
                return report
    return None


def fetch_delphi_ilinet(
    start_epiweek: int = 202540,
    end_epiweek: int = 202725,
    ttl_seconds: int = 10800,
    use_cache: bool = True,
) -> list[ILINetPoint]:
    """Fetch national wILI/ILI from CMU Delphi Epidata API."""
    url = f"{DELPHI_FLUVIEW_URL}?regions=nat&epiweeks={start_epiweek}-{end_epiweek}"
    payload = json.loads(fetch_text(url, ttl_seconds=ttl_seconds, use_cache=use_cache))
    rows = payload.get("epidata") or []
    out = [
        ILINetPoint(
            epiweek=int(r["epiweek"]),
            wili=float(r["wili"]),
            ili=float(r["ili"]),
            release_date=str(r.get("release_date", "")),
        )
        for r in rows
        if r.get("wili") is not None and r.get("ili") is not None
    ]
    out.sort(key=lambda p: p.epiweek)
    return out
