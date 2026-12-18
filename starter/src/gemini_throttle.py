"""Global request throttle for the Gemini Developer API free tier.

The free tier allows 15 generate_content requests/minute/model. A 50-case
evaluation issues ~6 LLM calls per case (plus loop-closure probes), which bursts
well past that and aborts the run with a 429 even with client-side retries.

ADK's LiteLlm binds `acompletion` at import time inside
`google.adk.models.lite_llm`, so patching `litellm.acompletion` has no effect --
the name must be replaced on the ADK module itself.

Usage (before any agent runs):
    from gemini_throttle import install_throttle
    install_throttle(rpm=15)
"""
from __future__ import annotations

import asyncio
import re
import time


_MAX_RETRIES = 8


def _retry_delay_from(message: str, attempt: int) -> float:
    """Prefer the API's own retryDelay; otherwise back off exponentially."""
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', message)
    if not m:
        m = re.search(r"retry in (\d+(?:\.\d+)?)s", message)
    if m:
        return float(m.group(1)) + 3.0
    return min(60.0, 5.0 * (2 ** attempt))


_lock = asyncio.Lock()
_last_call = 0.0
_min_interval = 0.0
_installed = False


async def _gate() -> None:
    """Serialize callers and hold a minimum interval between requests."""
    global _last_call
    async with _lock:
        now = time.monotonic()
        wait = _min_interval - (now - _last_call)
        if wait > 0:
            await asyncio.sleep(wait)
        _last_call = time.monotonic()


def install_throttle(rpm: int = 15, safety: float = 1.12) -> None:
    """Wrap ADK's acompletion so no more than `rpm` requests leave per minute.

    `safety` pads the interval (12% by default) because the quota window is
    server-side and does not line up exactly with ours.
    """
    global _min_interval, _installed
    _min_interval = (60.0 / max(rpm, 1)) * safety
    if _installed:
        return

    # ADK calls _ensure_litellm_imported() inside LiteLLMClient.acompletion, which
    # rebinds the module-level `acompletion` name at call time -- patching the module
    # global is silently undone on the first request. Wrap the *method* instead.
    from google.adk.models.lite_llm import LiteLLMClient

    _inner = LiteLLMClient.acompletion

    async def _throttled(self, *args, **kwargs):
        # LiteLLM's own num_retries fire *inside* acompletion, so they escape the
        # gate and re-burst the quota. Retries are owned here instead, and the
        # server-supplied retryDelay is honoured rather than guessed.
        kwargs["num_retries"] = 0
        last = None
        for attempt in range(_MAX_RETRIES):
            await _gate()
            try:
                return await _inner(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - re-raised below if terminal
                msg = str(exc)
                if "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                    raise
                last = exc
                delay = _retry_delay_from(msg, attempt)
                print(f"[throttle] 429 quota hit; sleeping {delay:.0f}s "
                      f"(attempt {attempt + 1}/{_MAX_RETRIES})", flush=True)
                await asyncio.sleep(delay)
        raise last

    LiteLLMClient.acompletion = _throttled
    _installed = True
    print(f"[throttle] Gemini free-tier pacing active: {rpm} req/min "
          f"({_min_interval:.2f}s between calls)")
