"""Pytest configuration and strict offline network/GenAI blocker.

All unit tests run 100% offline ($0.00 API spend) by default. Any attempt to
perform an outbound HTTP call, non-loopback socket connection, or Google GenAI
SDK network request raises ``OfflineNetworkBlockedError`` unless ``--run-live``
is explicitly passed on the pytest command line.
"""

from __future__ import annotations

import ipaddress
import socket
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest
import requests

# Ensure storyboard-agent root is importable regardless of working directory.
_STORYBOARD_AGENT_DIR = Path(__file__).resolve().parents[1]
if str(_STORYBOARD_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_STORYBOARD_AGENT_DIR))


class OfflineNetworkBlockedError(RuntimeError):
    """Raised when an offline test attempts a live network or GenAI API request."""


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live",
        action="store_true",
        default=False,
        help="Allow live outbound HTTP and Google GenAI API calls during tests.",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "live: mark test as requiring live network / Gemini API access (skipped without --run-live)",
    )


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    if config.getoption("--run-live"):
        return
    skip_live = pytest.mark.skip(reason="Live API test skipped without --run-live ($0.00 offline default)")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


def _is_loopback_host(host: Any) -> bool:
    if not host:
        return False
    host_str = str(host).strip().lower()
    if host_str in ("localhost", "127.0.0.1", "::1", "testserver"):
        return True
    try:
        return ipaddress.ip_address(host_str).is_loopback
    except ValueError:
        return False


def _is_loopback_url(url: Any) -> bool:
    raw = url.full_url if hasattr(url, "full_url") else str(url)
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme in ("file", "data"):
        return True
    return _is_loopback_host(parsed.hostname)


@pytest.fixture(autouse=True)
def _block_outbound_network_and_genai(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Strictly block all outbound HTTP, sockets, and GenAI API calls unless ``--run-live``."""
    if request.config.getoption("--run-live"):
        return

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_create_connection = socket.create_connection

    def _guard_socket_address(address: Any) -> None:
        if isinstance(address, tuple) and address:
            host = address[0]
            if not _is_loopback_host(host):
                raise OfflineNetworkBlockedError(
                    f"Outbound socket connection to '{host}' blocked in offline tests "
                    "(pass --run-live to allow)."
                )

    def _blocked_connect(self: socket.socket, address: Any) -> Any:
        _guard_socket_address(address)
        return orig_connect(self, address)

    def _blocked_connect_ex(self: socket.socket, address: Any) -> Any:
        _guard_socket_address(address)
        return orig_connect_ex(self, address)

    def _blocked_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        _guard_socket_address(address)
        return orig_create_connection(address, *args, **kwargs)

    orig_urlopen = urllib.request.urlopen

    def _blocked_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        if not _is_loopback_url(url):
            raise OfflineNetworkBlockedError(
                f"Outbound urllib request to '{url}' blocked in offline tests "
                "(pass --run-live to allow)."
            )
        return orig_urlopen(url, *args, **kwargs)

    orig_requests = requests.sessions.Session.request

    def _blocked_requests(self: requests.sessions.Session, method: str, url: str, *args: Any, **kwargs: Any) -> Any:
        if not _is_loopback_url(url):
            raise OfflineNetworkBlockedError(
                f"Outbound requests.{method} to '{url}' blocked in offline tests "
                "(pass --run-live to allow)."
            )
        return orig_requests(self, method, url, *args, **kwargs)

    orig_httpx_sync = httpx.HTTPTransport.handle_request
    orig_httpx_async = httpx.AsyncHTTPTransport.handle_async_request

    def _blocked_httpx_sync(self: httpx.HTTPTransport, req: httpx.Request) -> httpx.Response:
        if not _is_loopback_url(str(req.url)):
            raise OfflineNetworkBlockedError(
                f"Outbound httpx request to '{req.url}' blocked in offline tests "
                "(pass --run-live to allow)."
            )
        return orig_httpx_sync(self, req)

    async def _blocked_httpx_async(self: httpx.AsyncHTTPTransport, req: httpx.Request) -> httpx.Response:
        if not _is_loopback_url(str(req.url)):
            raise OfflineNetworkBlockedError(
                f"Outbound async httpx request to '{req.url}' blocked in offline tests "
                "(pass --run-live to allow)."
            )
        return await orig_httpx_async(self, req)

    monkeypatch.setattr(socket.socket, "connect", _blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked_connect_ex)
    monkeypatch.setattr(socket, "create_connection", _blocked_create_connection)
    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)
    monkeypatch.setattr(requests.sessions.Session, "request", _blocked_requests)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _blocked_httpx_sync)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _blocked_httpx_async)

    # Strictly block Google GenAI SDK API client calls even if wrapped differently.
    try:
        from google.genai._api_client import BaseApiClient  # pylint: disable=protected-access

        def _blocked_genai_sync(self: Any, *args: Any, **kwargs: Any) -> Any:
            raise OfflineNetworkBlockedError(
                "Live Google GenAI SDK call blocked in offline tests (pass --run-live to allow)."
            )

        async def _blocked_genai_async(self: Any, *args: Any, **kwargs: Any) -> Any:
            raise OfflineNetworkBlockedError(
                "Live async Google GenAI SDK call blocked in offline tests (pass --run-live to allow)."
            )

        monkeypatch.setattr(BaseApiClient, "request", _blocked_genai_sync)
        monkeypatch.setattr(BaseApiClient, "request_streamed", _blocked_genai_sync)
        monkeypatch.setattr(BaseApiClient, "async_request", _blocked_genai_async)
        monkeypatch.setattr(BaseApiClient, "async_request_streamed", _blocked_genai_async)
    except ImportError:
        pass
