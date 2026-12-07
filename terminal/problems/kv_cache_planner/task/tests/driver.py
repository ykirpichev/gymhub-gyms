"""Runs as uid 65534: the only process that imports the participant's code. One JSON case per line in,
one JSON answer per line out."""
import json
import sys

sys.path.insert(0, "/app")
from planner import max_concurrent_sequences  # noqa: E402

for line in sys.stdin:
    c = json.loads(line)
    try:
        out = max_concurrent_sequences(c["cfg"], c["gpu_mem_gib"], c["context_len"], c["weight_dtype"], c["kv_dtype"],
                                       c["reserve_frac"])
        print(json.dumps(out if isinstance(out, int) and not isinstance(out, bool) else repr(out)), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps(f"raised {type(exc).__name__}: {exc}"), flush=True)
