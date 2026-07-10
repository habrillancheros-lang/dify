"""First-token timeout plumbing for LLM streaming through the plugin daemon.

The per-node ``first_token_timeout`` is carried from the graphon LLM node down to the
plugin-daemon transport through a :class:`~contextvars.ContextVar`, so the intermediate
model-runtime layers (which don't take the value as a parameter) stay untouched.

Enforcement lives in the transport (``BasePluginClient._stream_request``): the value is
applied as httpx's per-request ``read`` timeout. The daemon withholds the HTTP response
headers until the model emits its first token and sends no heartbeat in the meantime, so
the ``read`` timeout measures time-to-first-token directly; on expiry httpx raises
``httpx.ReadTimeout`` and the transport surfaces it as ``FirstTokenTimeoutError``.
"""

from contextvars import ContextVar

# Seconds to wait for the first streamed token; ``None`` (or non-positive) disables the gate.
# Set by the workflow LLM adapter around the invoke generator, read in ``_stream_request``.
first_token_timeout_ctx: ContextVar[float | None] = ContextVar("first_token_timeout", default=None)
