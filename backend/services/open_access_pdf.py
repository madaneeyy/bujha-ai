"""
Downloading a paper's open-access PDF.

No database or network access at import time, so it can be tested on its
own. The URLs always come from OpenAlex, looked up on the server.
"""

from __future__ import annotations

import ipaddress
import socket
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen


MAX_PDF_BYTES = 50 * 1024 * 1024
DOWNLOAD_TIMEOUT_SECONDS = 45
RETRY_PAUSE_SECONDS = 2


class NotAPdfError(ValueError):
    """The host answered, but not with a PDF (often an HTML bot check)."""


def _is_public_http_url(url: str) -> bool:
    """Only download from public http(s) hosts (defence against SSRF)."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    try:
        for info in socket.getaddrinfo(parsed.hostname, None):
            address = ipaddress.ip_address(info[4][0])
            if (
                address.is_private
                or address.is_loopback
                or address.is_link_local
                or address.is_reserved
                or address.is_multicast
            ):
                return False
    except (socket.gaierror, ValueError):
        return False
    return True


def _download_open_access_pdf(pdf_url: str) -> bytes:
    if not _is_public_http_url(pdf_url):
        raise ValueError("The open-access PDF URL is not a public web address.")

    request = Request(
        pdf_url,
        headers={
            "User-Agent": "SmartResearchDashboard/0.1 (research project; open-access PDF ingestion)",
            "Accept": "application/pdf",
        },
    )
    with urlopen(request, timeout=DOWNLOAD_TIMEOUT_SECONDS) as response:
        content_length = response.headers.get("Content-Length")
        if content_length and int(content_length) > MAX_PDF_BYTES:
            raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
        data = response.read(MAX_PDF_BYTES + 1)

    if len(data) > MAX_PDF_BYTES:
        raise ValueError("The PDF is larger than the 50 MB ingestion limit.")
    # Publishers often answer bots with an HTML page instead of the PDF.
    if not data.startswith(b"%PDF-"):
        raise NotAPdfError("The publisher did not return a PDF.")
    return data


def _open_access_pdfs(work: dict[str, Any]) -> list[str]:
    """Every directly downloadable open-access PDF URL, best location first."""
    candidates = [(work.get("best_oa_location") or {}).get("pdf_url")]
    for location in work.get("locations") or []:
        if isinstance(location, dict) and location.get("is_oa"):
            candidates.append(location.get("pdf_url"))

    urls: list[str] = []
    for url in candidates:
        url = str(url or "").strip()
        if url and url not in urls:
            urls.append(url)
    return urls


def _is_transient(exc: Exception) -> bool:
    """Timeouts and connection failures are worth one more try; refusals are not."""
    if isinstance(exc, HTTPError):
        return exc.code >= 500 or exc.code == 429
    return isinstance(exc, (URLError, TimeoutError, ConnectionError, socket.timeout))


def _describe_failure(url: str, exc: Exception) -> str:
    host = urlparse(url).hostname or url
    if isinstance(exc, HTTPError):
        if exc.code in {401, 403}:
            return f"{host} refused automated downloads (HTTP {exc.code})"
        if exc.code == 404:
            return f"{host} answered \"not found\" (HTTP 404)"
        return f"{host} returned an error (HTTP {exc.code})"
    if isinstance(exc, NotAPdfError):
        return f"{host} returned a web page instead of the PDF"
    if _is_transient(exc):
        return f"{host} did not respond"
    return f"{host}: {exc}"


def _download_first_available_pdf(
    urls: list[str],
    download: Callable[[str], bytes] = _download_open_access_pdf,
    pause: Callable[[float], None] = time.sleep,
) -> tuple[bytes | None, str | None, list[str]]:
    """
    Try each URL in order; retry a URL once when the host did not respond.

    Returns (pdf bytes, the URL that worked, one plain-language failure per
    URL that did not).
    """
    failures: list[str] = []
    for url in urls:
        for attempt in (1, 2):
            try:
                return download(url), url, failures
            except Exception as exc:
                if attempt == 1 and _is_transient(exc):
                    pause(RETRY_PAUSE_SECONDS)
                    continue
                failures.append(_describe_failure(url, exc))
                break
    return None, None, failures


def _unavailable_reason(urls: list[str], failures: list[str]) -> str:
    if not urls:
        return "No open-access PDF is listed for this paper."
    return "The full text could not be downloaded: " + "; ".join(failures) + "."
