"""Shared HTTP client with retry and exponential backoff."""

import logging
import time
from typing import Any

import requests

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}


def build_session(user_agent: str = "nordpool-predict-baltics/0.1.0") -> requests.Session:
    """Create a configured requests Session."""
    session = requests.Session()
    session.headers.update({"User-Agent": user_agent, "Accept": "application/json"})
    return session


def get_json(
    session: requests.Session,
    url: str,
    *,
    params: dict[str, Any] | None = None,
    timeout: float = 30.0,
    max_retries: int = 4,
    backoff_base: float = 1.5,
) -> Any:
    """Fetch JSON from an endpoint with exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code in RETRYABLE_STATUS_CODES:
                wait_s = backoff_base * (2**attempt)
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        wait_s = max(wait_s, float(retry_after))
                    except ValueError:
                        pass
                logger.warning(
                    "HTTP %s from %s (attempt %d/%d); retrying in %.1fs",
                    response.status_code,
                    url,
                    attempt + 1,
                    max_retries + 1,
                    wait_s,
                )
                if attempt < max_retries:
                    time.sleep(wait_s)
                    continue
            if (
                400 <= response.status_code < 500
                and response.status_code not in RETRYABLE_STATUS_CODES
            ):
                response.raise_for_status()
            response.raise_for_status()
            return response.json()
        except requests.HTTPError as exc:
            resp = exc.response
            if (
                resp is not None
                and 400 <= resp.status_code < 500
                and resp.status_code not in RETRYABLE_STATUS_CODES
            ):
                raise
            last_exc = exc
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc

        if attempt < max_retries:
            wait_s = backoff_base * (2**attempt)
            logger.warning(
                "Request failed for %s (%s) (attempt %d/%d); retrying in %.1fs",
                url,
                last_exc,
                attempt + 1,
                max_retries + 1,
                wait_s,
            )
            time.sleep(wait_s)
        else:
            break
    raise RuntimeError(
        f"GET {url} failed after {max_retries + 1} attempts: {last_exc}"
    ) from last_exc
