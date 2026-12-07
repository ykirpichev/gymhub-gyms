"""Runs as uid 65534: the only process that imports the participant's code. Per input line, a JSON list
of base64 chunks; prints the JSON list of events from feed() over all chunks, then close()."""
import base64
import json
import sys

sys.path.insert(0, "/app")
from llmclient import SSEParser  # noqa: E402

for line in sys.stdin:
    chunks = [base64.b64decode(c) for c in json.loads(line)]
    try:
        parser = SSEParser()
        events = []
        for chunk in chunks:
            events.extend(parser.feed(chunk))
        events.extend(parser.close())
        print(json.dumps([{"event": e.get("event"), "data": e.get("data"), "id": e.get("id")} for e in events]), flush=True)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps(f"raised {type(exc).__name__}: {exc}"), flush=True)
