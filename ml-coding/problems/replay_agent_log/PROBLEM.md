# Resume an agent after a crash

An agent has been working for an hour when its machine restarts. Starting again costs the hour, and may charge the customer a second time. Write the loop so that it can be killed at any moment and started again from its log.

Write `run_agent(log, append, model, tools)` and return the final answer. The same function starts a new run and resumes an old one.

- `log`: the events saved so far, oldest first. Empty for a new run.
- `append(event)`: saves one event durably. It does not change `log`.
- `model(history)`: returns the next response, either `{"type": "tool", "tool": name, "args": dict}` or `{"type": "final", "answer": value}`.
- `tools`: a dict from name to `{"fn": callable, "idempotent": bool}`. Every requested name exists.

`history` is the list of all `"model"` and `"result"` events so far, in order, including those read from `log`.

**Events**, with `n` counting model responses from 0:

| Event | Saved |
|---|---|
| `{"kind": "model", "n": n, "response": response}` | after the model answers, before acting on it |
| `{"kind": "started", "n": n}` | just before a tool runs |
| `{"kind": "result", "n": n, "ok": True, "output": value}` | after the tool returned |
| `{"kind": "result", "n": n, "ok": False, "error": text}` | after it raised `e`, with `text = f"{type(e).__name__}: {e}"` |

Tools run as `fn(key, **args)` with `key = f"call-{n}"`. An idempotent tool given the same key again returns the first outcome without acting twice.

**Resuming**

- Never ask the model for a response that is in the log, and never run a tool whose result is in the log.
- If a tool was started and has no result, nobody knows whether it acted. Run it again if it is idempotent, saving a new `"started"` event. Otherwise do not run it: save `ok: False` with the error `"unknown outcome: interrupted"` and let the model decide.
- If the log already holds the final response, return its answer and do nothing else.

The grader kills the run at every possible point: before and after every save, and inside tools before and after they act. A kill is an exception derived from `BaseException`. It then resumes from the saved log, and checks the events, the model calls and the side effects.

```
model asks for charge(amount=5), then answers "done"; charge is not idempotent
killed right after charge took the money, resumed:
-> events: model 0, started 0, result 0 (ok False, "unknown outcome: interrupted"), model 1
   charged once, answer "done"
```

**Follow-ups** (answered in the worked solution)

- Can a tool without idempotency keys ever be run exactly once?
- You ship a new prompt while 500 runs are paused. What do you do with them?
