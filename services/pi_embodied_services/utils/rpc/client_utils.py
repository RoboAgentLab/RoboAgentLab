# Copyright 2026 The RPent Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by pi-embodied: import paths rewritten; the socket protocol is removed
# (HTTP only) and ``wait_for_ready`` takes any object with ``poll()``/``name``.

"""Client utility functions: endpoint parsing, server discovery, and readiness polling."""

from __future__ import annotations

import re
import time
from typing import TYPE_CHECKING, Any

from pi_embodied_services.utils.logging import get_logger

if TYPE_CHECKING:
    from pi_embodied_services.utils.rpc.rpc_client import RpcClient

logger = get_logger("client_utils")


def parse_endpoint(endpoint: str) -> tuple[str, str, int]:
    """Parse ``[protocol://]host:port`` into ``(protocol, host, port)``.

    Protocol defaults to ``http`` when the prefix is omitted.
    """
    if "://" in endpoint:
        protocol, _, rest = endpoint.partition("://")
    else:
        protocol, rest = "http", endpoint
    host, _, port = rest.partition(":")
    if not host or not port:
        raise ValueError(f"endpoint must be [protocol://]host:port, got {endpoint!r}")
    return protocol, host, int(port)


def split_token(endpoint: str) -> tuple[str, str | None]:
    """Split ``URL#token=HEX``, an endpoint of a server that requires its RPC token
    (services/PROTOCOL.md), into ``(URL, HEX)``; ``(endpoint, None)`` when it has no fragment.

    Any other fragment is an error, named without repeating it (it may hold a token).
    """
    url, sep, fragment = endpoint.partition("#")
    if not sep:
        return endpoint, None
    match = re.fullmatch(r"token=([0-9a-f]+)", fragment)
    if match is None:
        raise ValueError(
            "the endpoint's fragment must be '#token=' and the hex token of the server's "
            "'RPC server listening' line"
        )
    return url, match.group(1)


def make_rpc_client(endpoint: str, *, enable_sessions: bool = False) -> "RpcClient":
    """Build an HTTP client for ``endpoint``: ``[http://]host:port``, or that with ``#token=HEX``
    for a server that requires its RPC token (the client then sends it on every call)."""
    from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient

    url, token = split_token(endpoint)
    try:
        protocol, host, port = parse_endpoint(url)
    except ValueError:
        if token is None and "token" not in url:
            raise
        # Never repeat an endpoint that holds a token.
        raise ValueError(
            "the endpoint must be [http://]host:port#token=HEX (the URL and the hex token of "
            "the server's 'RPC server listening' line)"
        ) from None
    if protocol == "http":
        return HttpRpcClient(
            f"http://{host}:{port}", enable_sessions=enable_sessions, token=token
        )
    raise ValueError(f"endpoint protocol must be http, got {protocol!r}")


def wait_for_ready(
    client: "RpcClient",
    *,
    timeout_s: float = 300.0,
    poll_interval_s: float = 0.5,
    daemon: Any = None,
) -> None:
    """Poll ``client.call("healthz")`` until it succeeds or ``timeout_s`` elapses.

    If ``daemon`` is given and its subprocess exits before becoming ready,
    fail fast with ``RuntimeError`` (carrying the exit code) instead of
    blocking until ``timeout_s``.

    Once the server is reachable, if the client is session-aware (it owns a
    private ``_session_id``), this function registers the session with the
    server once. The sid stays private to the client; business code never
    sees it.
    """
    deadline = time.time() + timeout_s
    last_err: Exception | None = None
    while time.time() < deadline:
        if daemon is not None:
            rc = daemon.poll()
            if rc is not None:
                detail = last_err if last_err is not None else "no healthz attempt yet"
                raise RuntimeError(
                    f"{daemon.name} exited with code {rc} before becoming "
                    f"ready; check its log. last healthz error: {detail}"
                )
        try:
            client.call("healthz", timeout_s=1.0)
        except Exception as exc:
            last_err = exc
            time.sleep(poll_interval_s)
            continue
        sid = getattr(client, "_session_id", None)
        if sid is not None:
            try:
                client.call("session.register", timeout_s=30.0)
            except Exception as exc:
                raise RuntimeError(
                    f"server is reachable but session.register failed for "
                    f"sid={sid!r}: {exc}. The server process is now in a "
                    f"half-ready state; check its log."
                ) from exc
        return
    raise TimeoutError(
        f"server did not become ready within {timeout_s:.0f}s: {last_err}"
    )
