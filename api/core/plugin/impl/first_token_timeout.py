"""First-token timeout plumbing for LLM streaming through the plugin daemon.

The per-node ``first_token_timeout`` is carried from the graphon LLM node down to the
plugin-daemon transport through a :class:`~contextvars.ContextVar`, so the intermediate
model-runtime layers (which don't take the value as a parameter) stay untouched.

Enforcement lives in the transport (``BasePluginClient._stream_request``): the value is
applied as httpx's per-request ``read`` timeout. The daemon withholds the HTTP response
headers until the model emits its first token and sends no heartbeat in the meantime, so
the ``read`` timeout measures time-to-first-token directly; on expiry httpx raises
``httpx.ReadTimeout`` and the transport surfaces it as ``FirstTokenTimeoutError``.

Units: this value is in **seconds** everywhere on the Python side (it feeds straight into
``httpx.Timeout(read=...)``, which is seconds). The web UI exposes the field in milliseconds;
the millisecond->second conversion is graphon's responsibility, done before it calls
``DifyPreparedLLM.invoke_llm(first_token_timeout=...)``. Nothing in this repo divides by 1000,
so a value arriving here is already seconds -- do not add a conversion, and do not treat the
web-side millisecond bound as if it applied here.

Threading: the ContextVar only reaches the transport when ``_stream_request`` runs in the same
thread/context that ``_guarded_stream`` set it in. A future model-runtime layer that prefetches
the SSE stream on a background thread would read the default (``None``), so the gate silently
disables -- fail-open: no false timeouts, just no enforcement.
"""

from contextvars import ContextVar

# Seconds to wait for the first streamed token; ``None`` (or non-positive) disables the gate.
# Set by the workflow LLM adapter around the invoke generator, read in ``_stream_request``.
first_token_timeout_ctx: ContextVar[float | None] = ContextVar("first_token_timeout", default=None)
