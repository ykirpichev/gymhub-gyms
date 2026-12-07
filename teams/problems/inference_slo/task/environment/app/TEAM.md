# Incident: the inference server misses its SLO

**SLO:** p99 latency at most 5 s, and no request waits more than 4 s to start, on a normal day *and* in a
flood of chat traffic; every request is served, shed at the door, or cancelled by its client (none stuck
forever); the KV cache never leaks; the dashboard's fleet p99 is the real one.

`python3 loadtest.py` replays a day on the four workers and a flood on one small worker and tells you
what is wrong. Today it says the SLO is missed for four separate reasons. Each lives in its own module,
and each module has its own owner:

| Part | File | Symptom |
|---|---|---|
| `scheduler` | `serve/scheduler.py` | In the flood, long documents wait for minutes while chat turns fly by. |
| `kv_cache` | `serve/kv_cache.py` | Free KV blocks drift away from what the requests really hold, then run out; the server stalls. |
| `metrics` | `serve/metrics.py` | The dashboard's fleet p99 looks better than what users see. |
| `admission` | `serve/admission.py` | A handful of impossible requests (prompts larger than the whole cache) sit in the queue forever and block it. |

`serve/engine.py` is the serving loop. It is shared, nobody owns it, and the fix is not in it: the hidden
check replays other days with its own copy of it.

Each module's docstring is its contract. The hidden check tests every part on its own, through that
contract, and then the whole server. A part is worth 0.2; the whole server meeting the SLO is the last 0.2.

Working as a team: split the four parts, keep to your own file, merge often, and run `loadtest.py` on
the merged tree before you call it done.
