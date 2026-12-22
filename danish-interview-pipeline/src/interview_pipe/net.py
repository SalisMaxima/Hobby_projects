"""Loopback-only HTTP helpers that bypass proxies and reject redirects."""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def validate_loopback_url(url: str) -> str:
    """Validate that a URL targets a direct loopback endpoint with no credentials.

    Allows only http/https schemes targeting 'localhost' (verified to resolve solely
    to loopback addresses when resolvable) or an IP literal with ip.is_loopback.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValueError(
            f"Only http/https loopback URLs are allowed for local processing "
            f"(got scheme {parsed.scheme!r} in {url!r})."
        )
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"Embedded credentials are not allowed in local endpoint URL: {url!r}")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Missing hostname in local endpoint URL: {url!r}")

    if host == "localhost":
        try:
            infos = socket.getaddrinfo(host, None)
        except OSError:
            infos = []
        for info in infos:
            addr = str(info[4][0]).split("%", 1)[0]
            try:
                ip = ipaddress.ip_address(addr)
            except ValueError as exc:
                raise ValueError(
                    f"'localhost' resolved to unparseable address {addr!r} in {url!r}."
                ) from exc
            if not ip.is_loopback:
                raise ValueError(
                    f"'localhost' resolved to non-loopback address {addr!r} in {url!r}. "
                    "Check /etc/hosts before sending private interview data."
                )
    else:
        try:
            ip = ipaddress.ip_address(host)
        except ValueError as exc:
            raise ValueError(
                f"Refusing non-loopback endpoint host {host!r} in {url!r}. "
                "Private interview data may only be sent to localhost or loopback IPs (127.0.0.1, ::1)."
            ) from exc
        if not ip.is_loopback:
            raise ValueError(
                f"Refusing non-loopback IP {host!r} in {url!r}. "
                "Private interview data may only be sent to loopback addresses."
            )

    return url


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject all HTTP redirects so requests cannot be bounced off-device."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"Redirects are disabled for local-only endpoints (blocked redirect to {newurl})",
            headers,
            fp,
        )


def build_local_opener() -> urllib.request.OpenerDirector:
    """Return an opener that bypasses environment proxies and rejects redirects."""
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _NoRedirectHandler(),
    )


def local_urlopen(url_or_req: str | urllib.request.Request, timeout: int = 10) -> Any:
    """Open a validated loopback URL directly without proxies or redirects."""
    url = url_or_req.full_url if isinstance(url_or_req, urllib.request.Request) else url_or_req
    validate_loopback_url(url)
    opener = build_local_opener()
    return opener.open(url_or_req, timeout=timeout)
