"""Polite Metaculus REST API client with Retry-After backoff and pagination safety."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from flucast.data.cache import DEFAULT_USER_AGENT

METACULUS_API_BASE = "https://www.metaculus.com/api"
FLUSCAST_TOURNAMENT_SLUG = "flucasting-2026"
MINIBENCH_TOURNAMENT_SLUG = "minibench"


@dataclass(frozen=True)
class OpenQuestion:
    post_id: int
    question_id: int
    post_title: str
    question_title: str
    label: str
    qtype: str
    status: str
    unit: str
    open_time: str | None
    close_time: str | None
    resolve_time: str | None
    resolution_criteria: str
    description: str
    options: tuple[str, ...]
    raw_question: dict[str, Any]
    nr_forecasters: int = 0
    tournament_slug: str = ""


class MetaculusClient:
    """Zero-dependency Metaculus API client obeying rate limits and exact payload schemas."""

    def __init__(
        self,
        token: str | None = None,
        base_url: str = METACULUS_API_BASE,
        min_interval_seconds: float = 3.5,
        timeout: int = 30,
        max_retries: int = 4,
    ) -> None:
        self.token = token if token is not None else os.environ.get("METACULUS_TOKEN", "").strip() or None
        self.base_url = base_url.rstrip("/")
        self.min_interval_seconds = min_interval_seconds
        self.timeout = timeout
        self.max_retries = max_retries
        self._last_request_ts = 0.0

    def _throttle(self) -> None:
        if self.min_interval_seconds <= 0:
            return
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_interval_seconds:
            time.sleep(self.min_interval_seconds - elapsed)

    def _request_json(
        self,
        method: str,
        url: str,
        payload: Any = None,
        require_auth: bool = False,
    ) -> Any:
        if require_auth and not self.token:
            raise RuntimeError("METACULUS_TOKEN is required for authenticated API requests")

        headers: dict[str, str] = {
            "User-Agent": DEFAULT_USER_AGENT,
            "Accept": "application/json",
        }
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self.token:
            headers["Authorization"] = f"Token {self.token}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            self._throttle()
            req = urllib.request.Request(url, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    self._last_request_ts = time.monotonic()
                    body = resp.read().decode("utf-8", errors="replace")
                    return json.loads(body) if body.strip() else {}
            except urllib.error.HTTPError as exc:
                self._last_request_ts = time.monotonic()
                err_body = exc.read().decode("utf-8", errors="replace")[:500]
                last_err = RuntimeError(f"HTTP {exc.code} for {method} {url}: {err_body}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    try:
                        wait = float(retry_after) if retry_after else 3.5 * (attempt + 1)
                    except ValueError:
                        wait = 3.5 * (attempt + 1)
                    time.sleep(min(max(wait, 1.5), 45.0))
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                self._last_request_ts = time.monotonic()
                last_err = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.5 * (attempt + 1))
                    continue
                raise

        assert last_err is not None
        raise last_err

    def fetch_tournament_posts(
        self,
        tournament_slug: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch all posts for a tournament slug, guarding against Metaculus empty-page pagination."""
        params = urllib.parse.urlencode({"tournaments": tournament_slug, "limit": limit})
        url: str | None = f"{self.base_url}/posts/?{params}"
        seen_urls: set[str] = set()
        seen_ids: set[int] = set()
        posts: list[dict[str, Any]] = []

        while url and url not in seen_urls:
            seen_urls.add(url)
            data = self._request_json("GET", url)
            batch = data.get("results") or []
            if not batch:
                break
            added = 0
            for post in batch:
                pid = int(post["id"])
                if pid not in seen_ids:
                    seen_ids.add(pid)
                    posts.append(post)
                    added += 1
            if added == 0:
                break
            nxt = data.get("next")
            url = nxt if nxt and nxt != url else None
        return posts

    def fetch_open_questions(
        self,
        tournament_slug: str = FLUSCAST_TOURNAMENT_SLUG,
    ) -> list[OpenQuestion]:
        """Return all open sub-questions (single and group_of_questions) in a tournament."""
        posts = self.fetch_tournament_posts(tournament_slug)
        return extract_open_questions(posts, tournament_slug=tournament_slug)

    def submit_forecast(
        self,
        question_id: int,
        forecast_payload: dict[str, Any],
    ) -> Any:
        """Submit one forecast via POST /api/questions/forecast/."""
        body = [{"question": int(question_id), "source": "api", **forecast_payload}]
        return self._request_json(
            "POST",
            f"{self.base_url}/questions/forecast/",
            payload=body,
            require_auth=True,
        )

    def post_comment(
        self,
        post_id: int,
        text: str,
        is_private: bool = True,
        included_forecast: bool = True,
    ) -> Any:
        """Attach a private (default) or public rationale comment to a post."""
        body = {
            "on_post": int(post_id),
            "text": text,
            "is_private": is_private,
            "included_forecast": included_forecast,
        }
        return self._request_json(
            "POST",
            f"{self.base_url}/comments/create/",
            payload=body,
            require_auth=True,
        )


def extract_open_questions(
    posts: list[dict[str, Any]],
    tournament_slug: str = "",
) -> list[OpenQuestion]:
    """Flatten single questions and group_of_questions into open OpenQuestion entries."""
    out: list[OpenQuestion] = []
    for post in posts:
        if post.get("notebook"):
            continue
        post_id = int(post["id"])
        post_title = str(post.get("title") or "")
        nr = int(post.get("nr_forecasters") or 0)
        q = post.get("question")
        grp = post.get("group_of_questions")

        candidates: list[tuple[dict[str, Any], str, str]] = []
        if q:
            candidates.append(
                (q, str(q.get("resolution_criteria") or ""), str(q.get("description") or ""))
            )
        elif grp:
            g_res = str(grp.get("resolution_criteria") or "")
            g_desc = str(grp.get("description") or "")
            for sq in grp.get("questions") or []:
                candidates.append(
                    (
                        sq,
                        str(sq.get("resolution_criteria") or g_res),
                        str(sq.get("description") or g_desc),
                    )
                )

        for sq, res_crit, desc in candidates:
            if sq.get("status") != "open":
                continue
            out.append(
                OpenQuestion(
                    post_id=post_id,
                    question_id=int(sq["id"]),
                    post_title=post_title,
                    question_title=str(sq.get("title") or post_title),
                    label=str(sq.get("label") or ""),
                    qtype=str(sq.get("type") or ""),
                    status=str(sq.get("status") or ""),
                    unit=str(sq.get("unit") or ""),
                    open_time=sq.get("open_time"),
                    close_time=sq.get("scheduled_close_time"),
                    resolve_time=sq.get("scheduled_resolve_time"),
                    resolution_criteria=res_crit,
                    description=desc,
                    options=tuple(str(o) for o in (sq.get("options") or [])),
                    raw_question=sq,
                    nr_forecasters=nr,
                    tournament_slug=tournament_slug,
                )
            )
    return out


def build_forecast_payload(
    qtype: str,
    *,
    continuous_cdf: list[float] | None = None,
    probability_yes: float | None = None,
    probability_yes_per_category: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Build exact Metaculus API forecast dict for any supported question type."""
    if qtype in ("numeric", "discrete", "date"):
        if continuous_cdf is None:
            raise ValueError(f"continuous_cdf required for question type {qtype}")
        return {"continuous_cdf": continuous_cdf}
    if qtype == "binary":
        if probability_yes is None:
            raise ValueError("probability_yes required for binary question")
        p = float(probability_yes)
        if not (0.001 <= p <= 0.999):
            raise ValueError(f"binary probability must be in [0.001, 0.999], got {p}")
        return {"probability_yes": round(p, 4)}
    if qtype == "multiple_choice":
        if not probability_yes_per_category:
            raise ValueError("probability_yes_per_category required for multiple_choice")
        total = sum(probability_yes_per_category.values())
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"multiple_choice probabilities must sum to 1.0, got {total}")
        return {"probability_yes_per_category": probability_yes_per_category}
    raise ValueError(f"Unsupported Metaculus question type: {qtype}")
