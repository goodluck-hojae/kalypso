"""The contract between the Kalypso core and a serving engine.

The core never imports an engine. Each engine ships a small adapter package
(``vllm.kalypso`` in kalypso-vllm, ``sglang.kalypso`` in kalypso-sglang) that:

1. implements ``kalypso.execution.executor.LLMExecutor`` and passes an instance to
   ``QueryProcessor(..., executor=...)``;
2. sets ``app.state.engine_client`` to an object matching ``EngineClient`` below
   (vLLM's ``AsyncLLM`` matches it natively; SGLang uses ``SGLangEngineAdapter``);
3. mounts the ``/v1/semantic/*`` HTTP routes and stores the processor on
   ``app.state.query_processor``;
4. calls ``check_engine_api(<the version it was written for>)`` at startup.

Bump ``ENGINE_API`` whenever anything in this contract changes, and update both
adapters in the same root commit.
"""
from typing import Any, Protocol

ENGINE_API = 1

# Names the core passes to ``engine_core.call_utility_async`` (with their arguments).
UTILITIES = {
    "get_kv_cache_budget": "() -> int: KV-cache bytes available to Kalypso",
    "get_pinned_requests": "() -> list[dict]: requests whose KV the engine keeps pinned",
    "get_scheduler_state": "() -> dict: includes 'is_stuck' (bool)",
    "unpin_request": "(request_id: str) -> None",
    "unpin_requests": "(request_ids: list[str]) -> None",
}


class EngineCore(Protocol):
    async def call_utility_async(self, name: str, *args: Any) -> Any: ...


class EngineClient(Protocol):
    engine_core: EngineCore

    @property
    def errored(self) -> bool: ...

    async def abort(self, request_id: str) -> None: ...


def check_engine_api(adapter_version: int) -> None:
    if adapter_version != ENGINE_API:
        raise RuntimeError(
            f"Kalypso core ENGINE_API={ENGINE_API} but the engine adapter was written for "
            f"{adapter_version}; check out matching commits (git submodule update in the root repo)."
        )
