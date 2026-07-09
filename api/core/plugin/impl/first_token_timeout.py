"""First-token timeout plumbing for LLM streaming through the plugin daemon.

The per-node ``first_token_timeout`` is carried from the graphon LLM node down to this
transport layer through a :class:`~contextvars.ContextVar`, so the intermediate
model-runtime layers (which don't take the value as a parameter) stay untouched. While
waiting for the first streamed token the transport arms a wall-clock watchdog; if it
fires it shuts the underlying socket down to unblock the in-flight read, and the caller
raises ``FirstTokenTimeoutError``.
"""

import contextlib
import logging
import socket
import threading
from contextvars import ContextVar

import httpx

logger = logging.getLogger(__name__)

# Seconds to wait for the first streamed token; ``None`` disables the gate.
# Set by the workflow LLM adapter around the invoke generator, read in ``_stream_request``.
first_token_timeout_ctx: ContextVar[float | None] = ContextVar("first_token_timeout", default=None)


def _abort_response(response: httpx.Response) -> None:
    """Force the underlying socket closed to unblock a read in flight on another thread.

    ``response.close()`` alone does not interrupt a blocked ``iter_lines()`` read; shutting
    the raw socket down does. The socket is reached through httpx' ``network_stream``
    extension; if it isn't available we still fall back to ``response.close()``.
    """
    with contextlib.suppress(Exception):
        network_stream = response.extensions.get("network_stream")
        sock = network_stream.get_extra_info("socket") if network_stream is not None else None
        if sock is not None:
            sock.shutdown(socket.SHUT_RDWR)
    with contextlib.suppress(Exception):
        response.close()


class FirstTokenWatchdog:
    """Wall-clock guard that aborts a stream if the first token is too slow.

    First-token-only: it is disarmed as soon as the first token arrives, so later tokens
    are never limited. ``fired`` lets the caller tell a timeout abort apart from a genuine
    transport error.

    ``fire`` (timer thread) and ``disarm`` (consumer thread) are mutually exclusive: the
    first to settle wins, so a token arriving right on the deadline is never both yielded
    and aborted, and ``fired`` reliably means "timed out before the first token".
    """

    def __init__(self, seconds: float) -> None:
        self._seconds = seconds
        self._timer: threading.Timer | None = None
        self._response: httpx.Response | None = None
        self._lock = threading.Lock()
        self._settled = False
        self.fired = False

    def arm(self, response: httpx.Response) -> None:
        self._response = response
        timer = threading.Timer(self._seconds, self._fire)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _fire(self) -> None:
        with self._lock:
            if self._settled:
                return
            self._settled = True
            self.fired = True
        logger.warning("First token not received within %ss; aborting plugin daemon stream", self._seconds)
        if self._response is not None:
            _abort_response(self._response)

    def disarm(self) -> None:
        with self._lock:
            if self._settled:
                return
            self._settled = True
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
