import asyncio
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

from kalypso.budget import KVMemoryManager
from kalypso.query import Query
from kalypso import op_usage
from kalypso.controller import SemanticPlan
from kalypso import config
from kalypso.engine import Engine
from kalypso.execution.executor import Executor, owner_key
from kalypso.pin_registry import PinnedRequestRegistry


class QueryProcessor:
    STUCK_CHECK_INTERVAL_SEC = 2.0
    STUCK_CONFIRMATION_COUNT = 2
    UNPIN_COOLDOWN_SEC = 10.0
    LOG_QUERY_KV_STATS = True

    KV_STAT_KEYS = (
        "prefix_queries", "prefix_hits", "evicted_blocks", "prompt_tokens",
        "prefill_tokens_computed", "decode_tokens", "prefill_time_seconds",
        "decode_time_seconds", "inference_time_seconds", "preemptions",
    )

    def __init__(
        self,
        model_name,
        budget,
        engine: Engine,
        virtual_pinning: bool = False,
        blocking: bool = False,
        page_tokens: int = 1,
        state_pages: int = 0,
        pool_tokens: int | None = None,
        page_multiplier: int = 1,
    ):
        self.model_name = model_name
        self.virtual_pinning = virtual_pinning
        self.blocking = blocking
        KVMemoryManager.init(
            model_name, budget, page_tokens=page_tokens, state_pages=state_pages, pool_tokens=pool_tokens,
            page_multiplier=page_multiplier,
        )
        self.engine = engine
        print(f"[QueryProcessor] config: virtual_pinning={virtual_pinning} blocking={blocking} {config.describe()}")
        self.executor = Executor(engine)
        self._stuck_monitor_task = None
        self._last_unpin_at = 0.0
        self._consecutive_stuck_checks = 0
        self._consecutive_timeout_checks = 0

    @staticmethod
    def _query_kv_delta(
        before: dict[str, float] | None, after: dict[str, float] | None
    ) -> dict[str, int | float]:
        if before is None or after is None:
            return {"kv_stats_available": False}
        queried = max(0, round(after["prefix_queries"] - before["prefix_queries"]))
        reused = max(0, round(after["prefix_hits"] - before["prefix_hits"]))
        evicted = max(0, round(after["evicted_blocks"] - before["evicted_blocks"]))
        prompt_tokens = max(0, round(after["prompt_tokens"] - before["prompt_tokens"]))
        prefill_tokens_computed = max(
            0,
            round(
                after["prefill_tokens_computed"]
                - before["prefill_tokens_computed"]
            ),
        )
        decode_tokens = max(
            0,
            round(after["decode_tokens"] - before["decode_tokens"]),
        )
        preemptions = max(
            0,
            round(after["preemptions"] - before["preemptions"]),
        )
        return {
            "prefix_tokens_queried": queried,
            "prefix_tokens_reused": reused,
            "prefix_hit_fraction": reused / queried if queried else 0.0,
            "kv_blocks_evicted": evicted,
            "kv_eviction_metric_available": bool(
                after.get("eviction_metric_available", 0.0)
            ),
            # vLLM exposes cache misses, but does not distinguish cold tokens
            # from tokens recomputed after an earlier eviction without keeping
            # extra history in the core.
            "prefix_tokens_computed_on_miss": max(0, queried - reused),
            "prompt_tokens": prompt_tokens,
            "prefill_tokens_computed": prefill_tokens_computed,
            "decode_tokens": decode_tokens,
            "prefill_time_seconds": max(
                0.0,
                after["prefill_time_seconds"] - before["prefill_time_seconds"],
            ),
            "decode_time_seconds": max(
                0.0,
                after["decode_time_seconds"] - before["decode_time_seconds"],
            ),
            "inference_time_seconds": max(
                0.0,
                after["inference_time_seconds"]
                - before["inference_time_seconds"],
            ),
            "preemptions": preemptions,
            "llm_work_metrics_available": bool(
                after.get("llm_work_metrics_available", 0.0)
            ),
        }


    def parse(self, query: Query):
        operations = [] # An operation consists of (data, operator) pairs 
        return operations


    # TODO: Organize operations into a plan
    def plan(self, query: Query):
        print(f"[QueryProcessor] Planning for query: {query.query}")
        return query


    def _data_source(self, raw_request, query: Query):
        path = Path(query.data_path)
 
        if path.suffix.lower() == ".csv":
            for ctx in self._csv_reader(raw_request, path):
                yield ctx

 
    async def execute(
        self,
        raw_request,
        query: Query,
        blocking: bool | None = None,
    ):
        effective_blocking = self.blocking if blocking is None else blocking
        plan = SemanticPlan(
            self.executor,
            virtual_pinning=self.virtual_pinning,
            blocking=effective_blocking,
        )
        owner = owner_key(raw_request)
        query_id = f"query-{uuid4().hex}"
        started_at = monotonic()
        kv_before = self.engine.kv_stats()
        op_usage.snapshot_and_reset()
        # Each query registers its own stages; drop those of earlier queries so
        # they neither hold capacity nor act as donors/receivers.
        KVMemoryManager.get_instance().reset_stages()
        try:
            return await plan.execute(raw_request, query)
        finally:
            await self._cleanup_query_pins(owner)
            if self.LOG_QUERY_KV_STATS:
                stats = self._query_kv_delta(
                    kv_before,
                    self.engine.kv_stats(),
                )
                stats.update({
                    "query_id": query_id,
                    "elapsed_seconds": monotonic() - started_at,
                    "scope": "process_delta",
                })
                op_stats = op_usage.snapshot_and_reset()
                # Full record (incl. per-call latencies) goes to a file; the console gets a summary.
                stats_dir = Path(os.environ.get("KALYPSO_STATS_DIR", "kalypso_stats"))
                stats_dir.mkdir(parents=True, exist_ok=True)
                with open(stats_dir / f"{query_id}.json", "w") as f:
                    json.dump({"kv": stats, "ops": op_stats}, f, sort_keys=True)
                print(
                    "[QueryProcessor] QUERY_KV_STATS "
                    + json.dumps(stats, sort_keys=True)
                )
                print(
                    "[QueryProcessor] OP_TOKEN_STATS "
                    + json.dumps(op_usage.summarize(op_stats), sort_keys=True)
                )

    def start_stuck_monitor(self):
        if self._stuck_monitor_task is None or self._stuck_monitor_task.done():
            self._stuck_monitor_task = asyncio.create_task(self._monitor_stuck_scheduler())

    def stop_stuck_monitor(self):
        if self._stuck_monitor_task is not None and not self._stuck_monitor_task.done():
            self._stuck_monitor_task.cancel()

    async def _unpin(self, request_ids, reason: str) -> bool:
        print(f"[QueryProcessor] {reason}; unpinning {len(request_ids)} pinned requests")
        try:
            await asyncio.wait_for(self.engine.unpin(request_ids), timeout=self.STUCK_CHECK_INTERVAL_SEC)
        except asyncio.TimeoutError:
            print(f"[QueryProcessor] timed out while unpinning ({reason})")
            return False
        except Exception as exc:
            print(f"[QueryProcessor] failed to unpin ({reason}): {exc}")
            return False
        registry = PinnedRequestRegistry.instance()
        for request_id in request_ids:
            registry.remove(request_id)
        return True

    async def _unpin_all_after_cooldown(self, reason: str) -> bool:
        pinned_requests = PinnedRequestRegistry.instance().list()
        if not pinned_requests or monotonic() - self._last_unpin_at < self.UNPIN_COOLDOWN_SEC:
            return False
        if not await self._unpin([item["request_id"] for item in pinned_requests], reason):
            return False
        self._last_unpin_at = monotonic()
        return True

    async def _monitor_stuck_scheduler(self):
        while True:
            await asyncio.sleep(self.STUCK_CHECK_INTERVAL_SEC)
            if self.engine.errored:
                print("[QueryProcessor] engine is dead; stopping stuck monitor")
                return

            try:
                scheduler_state = await asyncio.wait_for(self.engine.scheduler_state(), timeout=2.0)
            except asyncio.TimeoutError:
                self._consecutive_timeout_checks += 1
                if (
                    self._consecutive_timeout_checks >= self.STUCK_CONFIRMATION_COUNT
                    and await self._unpin_all_after_cooldown("scheduler-state RPC timed out repeatedly")
                ):
                    self._consecutive_stuck_checks = 0
                    self._consecutive_timeout_checks = 0
                continue
            except Exception as exc:
                if self.engine.errored:
                    print("[QueryProcessor] engine is dead; stopping stuck monitor")
                    return
                print(f"[QueryProcessor] stuck monitor failed to query scheduler state: {exc}")
                continue

            self._consecutive_timeout_checks = 0
            if not scheduler_state.get("is_stuck"):
                self._consecutive_stuck_checks = 0
                continue
            self._consecutive_stuck_checks += 1
            if (
                self._consecutive_stuck_checks >= self.STUCK_CONFIRMATION_COUNT
                and await self._unpin_all_after_cooldown("detected stuck scheduler")
            ):
                self._consecutive_stuck_checks = 0

    async def _cleanup_query_pins(self, owner: str):
        pinned_requests = PinnedRequestRegistry.instance().list_by_owner(owner)
        if pinned_requests:
            await self._unpin([item["request_id"] for item in pinned_requests], "query finished")
