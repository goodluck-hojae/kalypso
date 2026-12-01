from abc import ABC, abstractmethod
from dataclasses import dataclass, field

# Bump when Engine changes; adapters check it at startup.
ENGINE_API = 2


@dataclass
class CompletionResult:
    text: str
    request_id: str
    finish_reason: str = ""
    usage: dict = field(default_factory=dict)


class Engine(ABC):
    name = "engine"

    # prompt: a string (completion) or chat messages. Lower priority = more urgent.
    @abstractmethod
    async def generate(self, raw_request, prompt, max_tokens: int, pin: bool = False,
                       priority: int = 0) -> CompletionResult: ...

    @abstractmethod
    async def unpin(self, request_ids: list[str]) -> None: ...

    @abstractmethod
    async def pinned_requests(self) -> list[dict]: ...

    # Must include "is_stuck".
    @abstractmethod
    async def scheduler_state(self) -> dict: ...

    @property
    @abstractmethod
    def errored(self) -> bool: ...

    # Cumulative counters keyed by QueryProcessor.KV_STAT_KEYS, or None.
    def kv_stats(self) -> dict | None:
        return None


def check_engine_api(adapter_version: int) -> None:
    if adapter_version != ENGINE_API:
        raise RuntimeError(
            f"Kalypso core ENGINE_API={ENGINE_API} but the engine adapter implements {adapter_version}; "
            "check out matching commits (git submodule update in the root repo)."
        )
