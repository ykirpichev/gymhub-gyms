# Incident: the retry storm

Our inference gateway sits in front of six model replicas. Last Tuesday one replica went flaky; the
gateway kept sending it traffic, every client retried three times at once, the other replicas filled up,
and a bad minute became a 40-minute outage. In the post-mortem we also found that prefix-affinity routing
piles every request with the same system prompt onto one replica, that a tenant's rate limit refills to
more than its capacity after a quiet night, and that we retried requests that had already streamed half
an answer.

Four modules, four owners. Each module's docstring is its contract.

| Part | File | Symptom | Kind of work |
|---|---|---|---|
| `ring` | `gw/ring.py` | one hot system prompt melts one replica | exact: consistent hashing with bounded loads |
| `limiter` | `gw/limiter.py` | bursts after quiet periods; wrong wait times | exact: integer token buckets |
| `breaker` | `gw/breaker.py` | a failing replica keeps getting traffic; recovery floods it | exact: a state machine with probes and backoff |
| `retry` | `gw/retry.py` | retries amplify outages, repeat streamed answers | **judgment**: `RETRY_POLICY.md` is the spec |

`sim/` (the gateway, replicas and their incidents, traffic) and `checks.py` are shared: nobody owns them
and the fix is not in them. The hidden check uses its own copies.

## How you are scored

- Each part, 0.2: its module alone, through its contract, against the verifier's reference, on hidden
  cases.
- The system, 0.2: whole gateway runs on hidden seeds (300 requests, five tenants, ten replica incidents).
  Every request's outcome, finishing tick, attempts and replicas tried, the breaker openings and the
  final retry budget must match the reference. Runs only once every part passes.

`python3 check.py` runs the public cases; `python3 check.py ring limiter` only those parts.

## Interfaces between parts

They meet in `sim/gateway.py`:

- `ring.pick` only sees replicas whose `breaker` is not open, and the gateway asks the breaker to `allow`
  the replica the ring picked; a half-open breaker lets exactly one probe through.
- The `limiter` is charged once per request; a rate-limited request waits the ticks `take` returns.
- `retry.decide` spends from the shared `Budget`; its `at` is when the gateway tries again, on a replica
  this request has not tried when there is one.

## Working as a team of people and agents

ring, limiter and breaker are exact and well specified: give them to agents with the docstring as the
brief. retry is the post-mortem's policy, with an order of rules that matters: a person should own or
approve it. Review every merge: plausible "improvements" that break a contract do get proposed. Keep to
your own file, merge often, and run `python3 check.py` on the merged tree.
