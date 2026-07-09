import socket
import threading
import time

import httpx
import pytest
from pytest_mock import MockerFixture

from core.plugin.impl.base import BasePluginClient
from core.plugin.impl.first_token_timeout import (
    FirstTokenWatchdog,
    _abort_response,
    first_token_timeout_ctx,
)
from graphon.model_runtime.errors.invoke import FirstTokenTimeoutError


@pytest.fixture(autouse=True)
def _isolate_ctx():
    """Keep the first-token-timeout ContextVar from leaking between tests."""
    token = first_token_timeout_ctx.set(None)
    try:
        yield
    finally:
        first_token_timeout_ctx.reset(token)


class _FakeResponse:
    """Minimal stand-in for httpx.Response used by the watchdog / _abort_response."""

    def __init__(self, *, network_stream: object | None = None) -> None:
        self.closed = False
        self.extensions: dict[str, object] = {}
        if network_stream is not None:
            self.extensions["network_stream"] = network_stream

    def close(self) -> None:
        self.closed = True


class _HangingStream:
    """Fake httpx stream context whose iter_lines() blocks until the response is aborted.

    Mirrors a plugin-daemon connection that accepted the request but produced no first
    token: no bytes arrive until the watchdog aborts, at which point the read raises.
    """

    def __init__(self) -> None:
        self._aborted = threading.Event()
        self.closed = False
        self.extensions: dict[str, object] = {}  # no network_stream -> socket shutdown is a no-op

    def __enter__(self) -> "_HangingStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def close(self) -> None:
        self.closed = True
        self._aborted.set()

    def iter_lines(self):
        if self._aborted.wait(timeout=30):
            raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")
        raise AssertionError("stream was not aborted within 30s")
        yield  # pragma: no cover - make this a generator


class _SlowSecondTokenStream:
    """First token arrives immediately, the second only after a gap longer than the timeout."""

    def __init__(self, *, gap: float) -> None:
        self._gap = gap
        self.closed = False
        self.extensions: dict[str, object] = {}

    def __enter__(self) -> "_SlowSecondTokenStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def close(self) -> None:
        self.closed = True

    def iter_lines(self):
        yield b"data: first"
        time.sleep(self._gap)
        yield b"data: second"


class _PlainStream:
    """Fully buffered stream, like the existing base-client test stub."""

    def __init__(self, lines: list[object]) -> None:
        self._lines = lines
        self.closed = False
        self.extensions: dict[str, object] = {}

    def __enter__(self) -> "_PlainStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def close(self) -> None:
        self.closed = True

    def iter_lines(self):
        return iter(self._lines)


def test_abort_response_shuts_down_socket_then_closes() -> None:
    shutdowns: list[int] = []

    class _Sock:
        def shutdown(self, how: int) -> None:
            shutdowns.append(how)

    class _NetworkStream:
        def get_extra_info(self, key: str) -> object | None:
            return _Sock() if key == "socket" else None

    response = _FakeResponse(network_stream=_NetworkStream())

    _abort_response(response)  # type: ignore[arg-type]

    assert shutdowns == [socket.SHUT_RDWR]
    assert response.closed is True


def test_abort_response_falls_back_to_close_without_network_stream() -> None:
    response = _FakeResponse()  # no network_stream extension

    _abort_response(response)  # type: ignore[arg-type]

    assert response.closed is True


def test_watchdog_fires_and_aborts_response() -> None:
    response = _FakeResponse()
    watchdog = FirstTokenWatchdog(0.1)

    watchdog.arm(response)  # type: ignore[arg-type]
    time.sleep(0.3)

    assert watchdog.fired is True
    assert response.closed is True


def test_watchdog_disarm_prevents_fire() -> None:
    response = _FakeResponse()
    watchdog = FirstTokenWatchdog(0.2)

    watchdog.arm(response)  # type: ignore[arg-type]
    watchdog.disarm()
    time.sleep(0.3)

    assert watchdog.fired is False
    assert response.closed is False


def test_stream_request_raises_first_token_timeout_when_first_token_is_slow(mocker: MockerFixture) -> None:
    client = BasePluginClient()
    stream = _HangingStream()
    mocker.patch("httpx.Client.stream", return_value=stream)
    first_token_timeout_ctx.set(0.3)

    started = time.monotonic()
    with pytest.raises(FirstTokenTimeoutError):
        list(client._stream_request("POST", "plugin/tenant/stream", data={"k": "v"}))
    elapsed = time.monotonic() - started

    # Fired at ~0.3s, not at the 600s daemon timeout.
    assert elapsed < 5.0
    assert stream.closed is True


def test_stream_request_does_not_gate_tokens_after_the_first(mocker: MockerFixture) -> None:
    client = BasePluginClient()
    stream = _SlowSecondTokenStream(gap=0.4)  # gap > timeout, but watchdog is disarmed after token 1
    mocker.patch("httpx.Client.stream", return_value=stream)
    first_token_timeout_ctx.set(0.2)

    result = list(client._stream_request("POST", "plugin/tenant/stream", data={"k": "v"}))

    assert result == ["first", "second"]
    assert stream.closed is False


def test_stream_request_does_not_arm_watchdog_when_timeout_unset(mocker: MockerFixture) -> None:
    client = BasePluginClient()
    mocker.patch("httpx.Client.stream", return_value=_PlainStream([b"", b"data: hello", "world"]))
    watchdog_cls = mocker.patch("core.plugin.impl.base.FirstTokenWatchdog")

    # ctx is None (autouse fixture) -> today's behavior, no watchdog.
    result = list(client._stream_request("POST", "plugin/tenant/stream", data={"k": "v"}))

    assert result == ["hello", "world"]
    watchdog_cls.assert_not_called()


def test_stream_request_treats_zero_timeout_as_disabled(mocker: MockerFixture) -> None:
    client = BasePluginClient()
    mocker.patch("httpx.Client.stream", return_value=_PlainStream([b"data: hello"]))
    watchdog_cls = mocker.patch("core.plugin.impl.base.FirstTokenWatchdog")
    first_token_timeout_ctx.set(0.0)  # 0 = off; must not arm a 0-second timer

    result = list(client._stream_request("POST", "plugin/tenant/stream", data={"k": "v"}))

    assert result == ["hello"]
    watchdog_cls.assert_not_called()


class _CleanEofOnAbortStream:
    """iter_lines() that blocks until aborted, then ends cleanly (no exception).

    Reproduces the case where the socket shutdown yields a graceful EOF rather than a
    transport error, so the timeout must be surfaced by the post-`with` backstop.
    """

    def __init__(self) -> None:
        self._aborted = threading.Event()
        self.closed = False
        self.extensions: dict[str, object] = {}

    def __enter__(self) -> "_CleanEofOnAbortStream":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def close(self) -> None:
        self.closed = True
        self._aborted.set()

    def iter_lines(self):
        self._aborted.wait(timeout=30)
        return  # clean end, no error raised
        yield  # pragma: no cover - make this a generator


def test_stream_request_raises_on_clean_eof_after_watchdog_fires(mocker: MockerFixture) -> None:
    client = BasePluginClient()
    stream = _CleanEofOnAbortStream()
    mocker.patch("httpx.Client.stream", return_value=stream)
    first_token_timeout_ctx.set(0.3)

    started = time.monotonic()
    with pytest.raises(FirstTokenTimeoutError):
        list(client._stream_request("POST", "plugin/tenant/stream", data={"k": "v"}))
    elapsed = time.monotonic() - started

    assert elapsed < 5.0
    assert stream.closed is True


def test_watchdog_aborts_a_real_blocked_httpx_stream() -> None:
    """End-to-end: socket.shutdown must unblock a genuinely blocked sync iter_lines().

    Guards the core mechanism against httpx/transport changes and proves the abort
    surfaces as a real httpx.RequestError (not just the hardcoded one in the mocks).
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    listener.listen(1)

    def _serve() -> None:
        conn, _ = listener.accept()
        try:
            conn.recv(65536)
            conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
            time.sleep(5)  # accept the request, never send the first token
        finally:
            conn.close()

    threading.Thread(target=_serve, daemon=True).start()

    client = httpx.Client(timeout=httpx.Timeout(30.0))
    watchdog = FirstTokenWatchdog(0.4)
    raised: BaseException | None = None
    started = time.monotonic()
    try:
        with client.stream("GET", f"http://127.0.0.1:{port}/") as response:
            watchdog.arm(response)
            try:
                for _line in response.iter_lines():
                    pass
            except httpx.RequestError as exc:
                raised = exc
            finally:
                watchdog.disarm()
    finally:
        client.close()
        listener.close()
    elapsed = time.monotonic() - started

    assert watchdog.fired is True
    assert raised is not None  # the shutdown surfaced as an httpx.RequestError
    assert elapsed < 3.0  # unblocked at ~0.4s, not the 30s httpx read timeout
