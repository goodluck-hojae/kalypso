import os

# Default Kalypso (the paper's qLLM setting): explicit pinning, admission on, no priority, 2x retries.
NOPRI = os.environ.get("KALYPSO_NOPRI", "1") == "1"          # 1 (default): every request gets priority -1; 0: operator priorities
NOADM = os.environ.get("KALYPSO_NOADM", "")                  # "1": pipeline executor, "blk": blocking executor
RETRY2X = os.environ.get("KALYPSO_RETRY2X", "1") == "1"      # 1 (default): sem_map retry with 2x max_tokens; 0: retry at the limit
TOKBUD = int(os.environ.get("KALYPSO_TOKBUD", "0") or 0)     # fixed sem_map first-attempt max_tokens
CAP = int(os.environ.get("KALYPSO_CAP", "0") or 0)            # fixed limit on tasks in flight (pipeline executor)
STATIC = tuple(float(f) for f in os.environ.get("KALYPSO_STATIC", "").split("_") if f)  # fixed stage memory split


def describe() -> str:
    return (f"nopri={NOPRI} noadm={NOADM or '-'} retry2x={RETRY2X} tokbud={TOKBUD or '-'} "
            f"cap={CAP or '-'} static={'_'.join(map(str, STATIC)) or '-'}")
