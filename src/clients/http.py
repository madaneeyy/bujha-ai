import time

import httpx


RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


def _retry_delay(
    response: httpx.Response | None,
    attempt: int,
    backoff: float,
) -> float:
    """Seconds to wait before the next attempt (honours Retry-After)."""
    if response is not None:
        retry_after = response.headers.get("Retry-After", "").strip()
        if retry_after.isdigit():
            return min(float(retry_after), 30.0)
    return backoff * (2 ** attempt)


def get(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: float = 30.0,
    retries: int = 0,
    backoff: float = 2.0,
) -> str:
    """
    GET a URL and return the response text.

    ``retries`` extra attempts are made for rate limiting (429), transient
    server errors (5xx) and timeouts, waiting ``backoff * 2**attempt``
    seconds (or the server's Retry-After) between attempts.
    """
    attempt = 0

    while True:
        response: httpx.Response | None = None

        try:
            response = httpx.get(
                url,
                params=params,
                headers=headers,
                timeout=timeout,
            )

            if (
                response.status_code in RETRYABLE_STATUS_CODES
                and attempt < retries
            ):
                time.sleep(_retry_delay(response, attempt, backoff))
                attempt += 1
                continue

            response.raise_for_status()
            return response.text

        except (httpx.TimeoutException, httpx.TransportError):
            if attempt >= retries:
                raise
            time.sleep(_retry_delay(None, attempt, backoff))
            attempt += 1
