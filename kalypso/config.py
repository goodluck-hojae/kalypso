import os

# Paper ablation switches; unset = default Kalypso.
NOPRI = os.environ.get("KALYPSO_NOPRI", "0") == "1"          # every LLM request gets priority -1
NOADM = os.environ.get("KALYPSO_NOADM", "")                  # "1": pipeline executor, "blk": blocking executor
RETRY2X = os.environ.get("KALYPSO_RETRY2X", "0") == "1"      # sem_map retry with 2x max_tokens instead of the limit
TOKBUD = int(os.environ.get("KALYPSO_TOKBUD", "0") or 0)     # fixed sem_map first-attempt max_tokens
CAP = int(os.environ.get("KALYPSO_CAP", "0") or 0)            # fixed limit on tasks in flight (pipeline executor)
STATIC = tuple(float(f) for f in os.environ.get("KALYPSO_STATIC", "").split("_") if f)  # fixed stage memory split


def describe() -> str:
    return (f"nopri={NOPRI} noadm={NOADM or '-'} retry2x={RETRY2X} tokbud={TOKBUD or '-'} "
            f"cap={CAP or '-'} static={'_'.join(map(str, STATIC)) or '-'}")
