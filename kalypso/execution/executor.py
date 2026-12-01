import time

from kalypso import config, op_usage
from kalypso.engine import CompletionResult, Engine
from kalypso.pin_registry import PinnedRequestRegistry


def owner_key(raw_request) -> str:
    return str(id(raw_request))


class Executor:
    def __init__(self, engine: Engine):
        self.engine = engine

    async def execute(self, raw_request, prompt, max_tokens: int, pin: bool = False,
                      priority: int = 0) -> CompletionResult:
        if config.NOPRI:
            priority = -1
        t0 = time.perf_counter()
        result = await self.engine.generate(raw_request, prompt, max_tokens, pin=pin, priority=priority)
        op_usage.record(result.usage, time.perf_counter() - t0)
        if pin:
            PinnedRequestRegistry.instance().add(
                result.request_id,
                kind="completion" if isinstance(prompt, str) else "chat",
                max_tokens=max_tokens,
                owner_key=owner_key(raw_request),
            )
        return result

    async def unpin(self, raw_request, request_id: str):
        await self.engine.unpin([request_id])
        PinnedRequestRegistry.instance().remove(request_id)
