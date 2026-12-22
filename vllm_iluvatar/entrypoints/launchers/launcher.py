# SPDX-License-Identifier: Apache-2.0
"""Give each API worker its own kernel-balanced TCP listener."""

from __future__ import annotations

import socket
from functools import wraps


def make_serve_http(original):
    @wraps(original)
    async def serve_http(app, sock, enable_ssl_refresh=False, **uvicorn_kwargs):
        private = None
        if (
            sock is not None
            and sock.family in (socket.AF_INET, socket.AF_INET6)
            and hasattr(socket, "SO_REUSEPORT")
            and sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT)
            and not sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN)
        ):
            # Passing one inherited socket to all workers does not create a
            # reuse-port group. The event loop winning accept() can own most
            # persistent client connections. Separate sockets let the kernel
            # distribute new connections, without closing keep-alive/SSE.
            private = socket.socket(sock.family, sock.type, sock.proto)
            try:
                private.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                private.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                if sock.family == socket.AF_INET6:
                    private.setsockopt(
                        socket.IPPROTO_IPV6,
                        socket.IPV6_V6ONLY,
                        sock.getsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY),
                    )
                private.bind(sock.getsockname())
                private.setblocking(False)
            except BaseException:
                private.close()
                raise
            # Bind first, then drop only this child's inherited descriptor.
            sock.close()
            sock = private
        try:
            return await original(app, sock, enable_ssl_refresh, **uvicorn_kwargs)
        finally:
            if private is not None:
                private.close()

    return serve_http
