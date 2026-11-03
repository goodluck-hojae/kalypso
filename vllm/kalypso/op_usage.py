"""Per-operator LLM token accounting.

Each LLM call is attributed to the operator that issued it (set via ``current_op``
around operator invocations). Per operator we sum the request ``usage`` returned by
vLLM: prompt tokens, prompt tokens served from the prefix cache (needs the server
flag ``--enable-prompt-tokens-details``), and generated tokens.

"Materialized" tokens = prompt - cached + generated: the KV that had to be
computed (and therefore written to the KV cache) for that operator.
Per call we also keep the latency (submit to response, seconds), listed under "latency_s".
"""
from collections import defaultdict
from contextvars import ContextVar

current_op: ContextVar[str] = ContextVar("kalypso_current_op", default="unknown")

_totals = defaultdict(lambda: defaultdict(int))
_latency = defaultdict(list)


def op_label(op, stage_id=None, index=None) -> str:
    name = op.__class__.__name__
    if stage_id is None:
        return f"{index}:{name}" if index is not None else name
    return f"s{stage_id}.{index}:{name}"


def record(usage: dict | None, latency_s: float | None = None) -> None:
    if latency_s is not None:
        _latency[current_op.get()].append(round(latency_s, 3))
    if not usage:
        return
    t = _totals[current_op.get()]
    prompt = int(usage.get("prompt_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached = int(details.get("cached_tokens") or 0)
    generated = int(usage.get("completion_tokens") or 0)
    t["calls"] += 1
    t["prompt_tokens"] += prompt
    t["cached_tokens"] += cached
    t["generated_tokens"] += generated
    t["materialized_tokens"] += prompt - cached + generated


def summarize(snapshot: dict) -> dict:
    """Copy of a snapshot with each per-call latency list replaced by n/mean/p50/p99/max."""
    out = {}
    for op, v in snapshot.items():
        v = dict(v)
        lat = sorted(v.pop("latency_s", []))
        if lat:
            n = len(lat)
            v["latency"] = {"n": n, "mean": round(sum(lat) / n, 3), "p50": lat[n // 2],
                            "p99": lat[min(n - 1, int(n * 0.99))], "max": lat[-1]}
        out[op] = v
    return out


def snapshot_and_reset() -> dict:
    out = {op: dict(v) for op, v in _totals.items()}
    for op, lat in _latency.items():
        out.setdefault(op, {})["latency_s"] = lat
    _totals.clear()
    _latency.clear()
    return out
