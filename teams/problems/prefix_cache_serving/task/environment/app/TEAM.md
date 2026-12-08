# Incident: shared prompts, wrong answers

Our LLM serving engine turned on three things at once to serve more users per GPU: a **prefix cache**
(requests that share a system prompt share its KV blocks), **parallel sampling** (two answers to one
prompt share blocks until they diverge, then copy on write) and **speculative decoding** (a small draft
model proposes tokens, the big model accepts or rejects them). Since then: answers that are slightly off,
mojibake in streamed text, a stop string that leaks into the output, blocks that never come back, and
interactive users stuck behind batch jobs.

Five modules, five owners. Each module's docstring is its contract.

| Part | File | Symptom | Kind of work |
|---|---|---|---|
| `blocks` | `serve/blocks.py` | double frees go unnoticed, copy-on-write leaks blocks | small, exact: reference counts |
| `prefix` | `serve/prefix.py` | prompts with the same block but a different start share KV; cache never shrinks safely | exact: hash chains, LRU over leaves |
| `spec` | `serve/spec.py` | outputs drift from what the big model alone would say; floats | exact maths: rejection sampling with integers |
| `stream` | `serve/stream.py` | `é` arrives as two `�`, `EN` + `D` never stops | exact: incremental UTF-8, stop-string hold-back |
| `scheduler` | `serve/scheduler.py` | batch jobs jump the queue, interactive users wait forever | **judgment**: `POLICY.md` is the spec; read it closely |

`sim/` (the engine, the toy models, the workload) and `checks.py` are shared: nobody owns them and the
fix is not in them. The hidden check uses its own copies.

## How you are scored

- Each part, 0.15: its module alone, through its contract, against the verifier's reference, on hidden
  cases (other seeds and sizes than `examples.json`).
- The system, 0.25: whole runs of the engine with all five of your modules, on hidden seeds and three
  KV-cache sizes. Every request's text, the step it finished and how often it was preempted must match
  the reference exactly, and no KV block may leak. It only runs once every part passes.

`python3 check.py` runs the public cases; `python3 check.py spec stream` only those parts.

## Interfaces between parts

The parts meet only in the engine (`sim/engine.py`), through these contracts:

- `prefix` holds blocks through the pool's `ref`/`release`/`refcount` (`blocks`' contract). A block the
  cache evicts must really be free for the engine (pool refcount 1 before the release).
- The engine calls `pool.writable(last)` before appending to a block a forked sibling shares; `blocks`
  must drop exactly one reference to the old block.
- The engine computes each request's `need` and `held` from the pool and the cache, and the scheduler
  plans with them; a scheduler that overcommits makes the engine run out of blocks.
- `spec.verify`'s tokens go through each sequence's `stream.Decoder`; text the decoder already sent is
  never taken back.

## Working as a team of people and agents

Four parts are exact and well specified (a good fit for agents, with the docstring as the brief); the
scheduler is a careful reading of a policy, so a person should own or approve it. Review every merge:
plausible-looking changes that break a contract do get proposed. Keep to your own file, merge often, and
run `python3 check.py` on the merged tree before you call it done.
