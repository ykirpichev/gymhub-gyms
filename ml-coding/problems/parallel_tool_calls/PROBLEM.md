# Run tool calls concurrently

A model often asks for several tools at once: two searches, a file read, then a summary that needs all three. Running them one by one wastes seconds. Running them carelessly overloads a service, lets one slow call block the rest, or leaves tasks running after the user has gone.

Write `async def run_calls(calls, tools, limit, timeout)`.

- `calls`: a list of dicts `{"id": str, "tool": str, "args": dict, "after": [ids]}`. Ids are unique.
- `tools`: a dict from name to an async function, called as `await tools[name](**args)`.
- `limit`: how many tools may run at once, at least 1.
- `timeout`: seconds allowed for each tool run, measured from its own start.

Return one dict per call, **in input order**:

| Outcome | Result |
|---|---|
| returned a value | `{"id": id, "status": "ok", "output": value}` |
| raised `e` | `{"id": id, "status": "error", "error": f"{type(e).__name__}: {e}"}` |
| ran longer than `timeout` | `{"id": id, "status": "timeout"}` |
| a call in `after` did not end `"ok"` | `{"id": id, "status": "skipped"}`; the tool is not run |

**Schedule.** A call is ready when every call in its `after` list has ended `"ok"`. Whenever fewer than `limit` tools are running and a call is ready, start the ready call that comes first in `calls`, at once. Do not wait for a batch to finish.

**Before starting anything**, raise `ValueError` if a tool name or an id in `after` is unknown, or if the dependencies form a cycle.

**Cancellation.** If the task running `run_calls` is cancelled, cancel every running tool, wait until they have cleaned up, start nothing more, and let the `CancelledError` propagate.

```
calls = [{"id": "a", "tool": "search", "args": {"q": "gpu"}, "after": []},
         {"id": "b", "tool": "search", "args": {"q": "cpu"}, "after": []},
         {"id": "c", "tool": "join", "args": {}, "after": ["a", "b"]}]
await run_calls(calls, tools, limit=2, timeout=5.0)
-> [{"id": "a", "status": "ok", "output": ...}, {"id": "b", ...}, {"id": "c", ...}]
```

The grader uses a simulated clock, so waiting costs nothing and start times are checked exactly. Use `asyncio` only, without threads or `time`.

**Follow-ups** (answered in the worked solution)

- A tool blocks the event loop with a synchronous HTTP call. What happens to the timeouts?
- Which of these calls would you retry?
- Two calls write to the same file. Who should prevent the conflict?
