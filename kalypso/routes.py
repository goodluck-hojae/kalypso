import asyncio
import csv
import os
import tempfile
import uuid

import pydantic
from fastapi import APIRouter, HTTPException, Request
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


def _materialize_records_to_csv(records: list, text_column: str | None = None) -> str:
    """Write inline records to a temp CSV so the path-based reader
    (kalypso.data.data._csv_reader) consumes them unchanged, columns intact.
    That reader picks a row's text from a "data" column, a "Text"/"Sentences"
    pair, a plain "Text" column, or else joins every column, in that order.

    A plain cell value (str/int/float) becomes a {"data": value} row. Records
    must be all row objects or all plain values: the reader takes "data"
    whenever the column is merely present, so a mixed list would read every
    row object as blank. text_column copies the named column into "data"
    (tried first), keeping the original columns for ops that use them."""
    is_dict_row = [isinstance(record, dict) for record in records]
    if any(is_dict_row) and not all(is_dict_row):
        raise HTTPException(
            status_code=400,
            detail="records must be all row objects or all plain values, not a mix of both.",
        )
    if not all(is_dict_row):
        if text_column is not None:
            raise HTTPException(
                status_code=400,
                detail="text_column requires row-object records, not plain values.",
            )
        records = [{"data": str(record)} for record in records]
    elif text_column is not None:
        missing = [i for i, record in enumerate(records) if text_column not in record]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f'text_column "{text_column}" missing from record(s) at index {missing[:5]}.',
            )
        records = [{**record, "data": record[text_column]} for record in records]

    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)
    if not fieldnames:
        fieldnames = ["data"]

    fd, path = tempfile.mkstemp(prefix="kalypso_records_", suffix=".csv")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(records)
    return path


@router.post("/v1/semantic/query")
async def semantic_query(sem_request: interface.SemanticQueryRequest, raw_request: Request):
    processor = _processor(raw_request)
    if processor is None:
        return JSONResponse(status_code=503, content={"error": "kalypso_disabled"})

    if bool(sem_request.data_path) == bool(sem_request.records):
        raise HTTPException(
            status_code=400,
            detail="Exactly one of data_path or records must be provided.",
        )
    temp_path = None
    if sem_request.records:
        temp_path = _materialize_records_to_csv(sem_request.records, sem_request.text_column)
    data_path = sem_request.data_path or temp_path

    started = asyncio.get_running_loop().time()
    print(f"[kalypso] query data_path={data_path} ops={sem_request.ops}")
    try:
        out_ctxs = await processor.execute(
            raw_request,
            query.Query(sem_request.ops, data_path),
            blocking=sem_request.blocking,
        )
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except OSError:
                pass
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
