"""Lightweight disk cache and resilient stdlib HTTP fetcher."""

from __future__ import annotations

import hashlib
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_USER_AGENT = "flucast-metaculus-bot/0.1 (+https://github.com/baijl9924/flucast-metaculus-bot)"


def cache_dir() -> Path:
    base = os.environ.get("FLUCAST_CACHE_DIR", ".cache/flucast")
    p = Path(base)
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_text(
    url: str,
    ttl_seconds: int = 3600,
    timeout: int = 30,
    retries: int = 3,
    headers: dict[str, str] | None = None,
    use_cache: bool = True,
) -> str:
    """Fetch URL content as UTF-8 text with disk TTL caching and Retry-After backoff."""
    digest = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    cpath = cache_dir() / f"{digest}.cache"
    if use_cache and ttl_seconds > 0 and cpath.exists():
        age = time.time() - cpath.stat().st_mtime
        if age < ttl_seconds:
            return cpath.read_text(encoding="utf-8", errors="replace")

    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)

    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=req_headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                text = resp.read().decode("utf-8", errors="replace")
            if use_cache and ttl_seconds > 0:
                cpath.write_text(text, encoding="utf-8")
            return text
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                try:
                    wait = float(retry_after) if retry_after else 2.5 * (attempt + 1)
                except ValueError:
                    wait = 2.5 * (attempt + 1)
                time.sleep(min(max(wait, 1.0), 30.0))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise

    assert last_err is not None
    raise last_err
