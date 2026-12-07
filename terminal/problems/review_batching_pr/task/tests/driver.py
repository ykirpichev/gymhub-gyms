"""Runs as uid 65534: the only process that imports the participant's code.

Reads one case per line ({"requests", "max_batch_size", "max_batch_tokens", "pad_id"}) and prints
{"results": ..., "batches": [[rows, [row widths...]], ...]} or {"error": <exception class>}.
"""
import json
import sys

sys.path.insert(0, "/app")
from batcher import run_batched  # noqa: E402


def model_output(tok, j):
    return (tok * 31 + j * 7) % 1009


for line in sys.stdin:
    case = json.loads(line)
    batches = []

    def model_fn(rows):
        rows = [list(r) for r in rows]
        batches.append([len(rows), [len(r) for r in rows], [r.count(case["pad_id"]) for r in rows]])
        return [[model_output(tok, j) for j, tok in enumerate(row)] for row in rows]

    try:
        results = run_batched([list(r) for r in case["requests"]], model_fn, case["max_batch_size"],
                              case["max_batch_tokens"], pad_id=case["pad_id"])
        print(json.dumps({"results": [list(r) for r in results], "batches": batches}), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"error": type(exc).__name__, "batches": batches}), flush=True)
