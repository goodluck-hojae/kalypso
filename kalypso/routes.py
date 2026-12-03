import asyncio
import uuid

import pydantic
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from kalypso import interface, query
from kalypso.budget import KVMemoryManager
from kalypso.pin_registry import PinnedRequestRegistry

router = APIRouter()

ENGINE_TIMEOUT_SEC = 2.0


class UnpinPinnedRequestsRequest(pydantic.BaseModel):
    request_ids: list[str] | None = None


def _processor(raw_request: Request):
    return getattr(raw_request.app.state, "query_processor", None)


def _unresponsive(**extra):
    return JSONResponse(status_code=504, content={"error": "engine_unresponsive", **extra})


@router.get("/v1/semantic/healthz")
async def semantic_healthz(raw_request: Request):
    processor = _processor(raw_request)
    return {
        "status": "ok",
        "engine": processor.engine.name if processor else None,
        "query_processor_initialized": processor is not None,
    }


@router.get("/v1/semantic/budget")
@router.post("/v1/semantic/dummy")
async def semantic_budget(raw_request: Request):
    return {"budget": KVMemoryManager.get_instance().capacity()}


@router.get("/v1/semantic/pinned")
async def get_pinned_requests(raw_request: Request):
    pinned_requests = PinnedRequestRegistry.instance().list()
    return {"count": len(pinned_requests), "pinned_requests": pinned_requests}


@router.get("/v1/semantic/pinned/engine")
async def get_engine_pinned_requests(raw_request: Request):
    try:
        pinned = await asyncio.wait_for(
            _processor(raw_request).engine.pinned_requests(), timeout=ENGINE_TIMEOUT_SEC
        )
    except asyncio.TimeoutError:
        return _unresponsive()
    return {
        "count": len(pinned),
        "pinned_blocks": sum(p.get("pinned_blocks", 0) for p in pinned),
        "pinned_requests": pinned,
    }


@router.get("/v1/semantic/scheduler_state")
async def get_scheduler_state(raw_request: Request):
    try:
        return await asyncio.wait_for(
            _processor(raw_request).engine.scheduler_state(), timeout=ENGINE_TIMEOUT_SEC
        )
    except asyncio.TimeoutError:
        return _unresponsive()


@router.post("/v1/semantic/pinned/unpin")
async def unpin_pinned_requests(payload: UnpinPinnedRequestsRequest, raw_request: Request):
    registry = PinnedRequestRegistry.instance()
    current_pinned = registry.list()
    current_ids = [item["request_id"] for item in current_pinned]
    requested = payload.request_ids if payload.request_ids is not None else current_ids
    request_ids = [request_id for request_id in requested if request_id in set(current_ids)]

    if not request_ids:
        return {"unpinned_count": 0, "unpinned_request_ids": [], "remaining_pinned_requests": current_pinned}

    try:
        await asyncio.wait_for(
            _processor(raw_request).engine.unpin(request_ids), timeout=ENGINE_TIMEOUT_SEC
        )
    except asyncio.TimeoutError:
        return _unresponsive(
            unpinned_count=0,
            requested_request_ids=request_ids,
            remaining_pinned_requests=registry.list(),
        )

    for request_id in request_ids:
        registry.remove(request_id)
    return {
        "unpinned_count": len(request_ids),
        "unpinned_request_ids": request_ids,
        "remaining_pinned_requests": registry.list(),
    }


def _row(ctx) -> dict:
    outputs = []
    for item in ctx.output:
        if isinstance(item, dict) and len(item) == 1:
            op_name, value = next(iter(item.items()))
            outputs.append({"op": op_name, "value": value})
        else:
            outputs.append({"op": "unknown", "value": item})
    return {
        "idx": getattr(ctx.state, "idx", None),
        "input_context": getattr(ctx.input, "data", None),
        "right_input_context": getattr(ctx.input, "right_data", None),
        "outputs": outputs,
    }


@router.post("/v1/semantic/query")
async def semantic_query(sem_request: interface.SemanticQueryRequest, raw_request: Request):
    processor = _processor(raw_request)
    if processor is None:
        return JSONResponse(status_code=503, content={"error": "kalypso_disabled"})

    started = asyncio.get_running_loop().time()
    print(f"[kalypso] query data_path={sem_request.data_path} ops={sem_request.ops}")
    out_ctxs = await processor.execute(
        raw_request,
        query.Query(sem_request.ops, sem_request.data_path),
        blocking=sem_request.blocking,
    )
    return {
        "request_id": uuid.uuid4().hex,
        "model_name": processor.model_name,
        "data_path": sem_request.data_path,
        "ops": sem_request.ops,
        "blocking": sem_request.blocking,
        "num_output_rows": len(out_ctxs),
        "latency_sec": round(asyncio.get_running_loop().time() - started, 3),
        "results": [_row(ctx) for ctx in out_ctxs],
    }
