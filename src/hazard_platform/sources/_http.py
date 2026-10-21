"""One retry policy for every byte-returning source fetch.

Why this is shared rather than written per reader
-------------------------------------------------
A long fetch over a public archive WILL hit a transient failure. gridMET
lost a 1,800-request run to a single 502 forty minutes in; NWM lost a
798-chunk run to ``[Errno 104] Connection reset by peer`` after 45 chunks,
in a reader written hours after the gridMET retry was added. That is the
same defect three times, and the reason is that each reader carried its own
request code, so the fix did not travel.

So the policy lives here and the readers call it. A fourth reader that
forgets to retry is a fourth reader that does not use this module, which is
a visible omission rather than an invisible one.

What is retried, and what is not
--------------------------------
Retried: connection resets, timeouts, incomplete reads, and the 429/5xx
statuses that mean "ask again". A public archive under load returns these
and they clear.

NOT retried: 4xx other than 429. A bad key, a typo'd station, a range past
the end of a file - repeating those just produces the same error more
slowly, and one typo should not become hundreds of requests.
"""

from __future__ import annotations

import http.client
import logging
import socket
import time
import urllib.error
import urllib.request

logger = logging.getLogger(__name__)

__all__ = ["TRANSIENT", "TRANSIENT_STATUS", "fetch"]

#: Exceptions that mean "ask again".
TRANSIENT: tuple[type[BaseException], ...] = (
    http.client.IncompleteRead,
    http.client.HTTPException,
    ConnectionResetError,
    ConnectionAbortedError,
    socket.timeout,
    TimeoutError,
)

#: HTTP statuses that mean "ask again".
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})

DEFAULT_ATTEMPTS = 5
BACKOFF_BASE_S = 2.0


def fetch(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_s: float = 300.0,
    attempts: int = DEFAULT_ATTEMPTS,
    label: str | None = None,
    none_on_404: bool = False,
) -> bytes | None:
    """Fetch ``url``, retrying transient failures with exponential backoff.

    Args:
        url: What to fetch.
        headers: Extra request headers; a ``User-Agent`` is added if absent.
        timeout_s: Per-attempt socket timeout.
        attempts: Total tries before giving up.
        label: Name used in log lines and the final error.
        none_on_404: Return ``None`` instead of raising when the object is
            absent. Archives have gaps, and a gap is a fact rather than a
            failure - but it must be the caller who decides that.

    Raises:
        RuntimeError: On a non-transient failure, or after ``attempts``
            transient ones.
    """
    name = label or url.rsplit("/", 1)[-1]
    request_headers = {"User-Agent": "hazard-platform/validation"}
    request_headers.update(headers or {})
    last: BaseException | None = None
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404 and none_on_404:
                return None
            if exc.code not in TRANSIENT_STATUS:
                raise RuntimeError(
                    f"{name}: HTTP {exc.code} is not a transient status, so "
                    "retrying would only repeat it. Check the key, the date "
                    f"range and the service. URL: {url}"
                ) from exc
            last = exc
        except TRANSIENT as exc:
            last = exc
        except urllib.error.URLError as exc:
            # URLError wraps the socket error, so the transient cases
            # (reset, timeout) arrive here rather than above.
            if not isinstance(exc.reason, (*TRANSIENT, OSError)):
                raise RuntimeError(f"{name}: {exc.reason}. URL: {url}") from exc
            last = exc
        if attempt < attempts:
            delay = BACKOFF_BASE_S * 2 ** (attempt - 1)
            logger.warning(
                "%s: %s on attempt %d/%d; retrying in %.0fs",
                name, type(last).__name__, attempt, attempts, delay,
            )
            time.sleep(delay)
    raise RuntimeError(
        f"{name}: failed {attempts} times, last {type(last).__name__}: "
        f"{last}. These are transient failures, so this means the service "
        "is refusing rather than the request being wrong - anything already "
        f"cached is kept, so re-running resumes. URL: {url}"
    )
