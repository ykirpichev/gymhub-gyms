# Scheduling policy (serving team, v3)

Product's rules for who runs when the KV cache is full. They are the contract for `serve/scheduler.py`:
the hidden check feeds the scheduler states and compares its decisions with these rules, and the
whole-system replay measures when every request finishes.

Each step the engine calls `plan(running, waiting, free_blocks, step, config)`.

- `running`: the requests in the batch, each `{"id", "tier", "arrival", "admitted_at", "need", "held"}`.
  `need` is how many blocks it needs this step (the engine's worst case); `held` is how many blocks
  preempting it would give back.
- `waiting`: the queue, each `{"id", "tier", "arrival", "need"}`; `need` is what admitting it costs.
- `tier` is `"interactive"` (a person is watching tokens arrive) or `"batch"` (offline jobs).
- `config`: `{"max_running", "starve_after", "rescue_after"}`.

It returns `{"preempt": [ids], "admit": [ids]}`, each list in the order the decisions were taken.

**Spare blocks.** `spare = free_blocks + (held of every request preempted this step) - (need of every
running request that stays) - (need of every request admitted this step)`. A decision may never make
spare negative.

## 1. Keep the running requests running

If the running requests' needs do not fit (`spare < 0` before any decision), preempt running requests,
one at a time, until they fit. The victim is always the next in **victim order**: batch before
interactive; within a tier, the most recently admitted first (largest `admitted_at`; ties: larger `id`
first).

## 2. The queue

Waiting requests are admitted in this order: first the **front queue**, then the **back queue**, each
sorted by `arrival` (ties: smaller `id` first).

- Front queue: every interactive request, and every batch request that has waited too long
  (`step - arrival >= starve_after`). A batch request in the front queue is *promoted*.
- Back queue: the other batch requests.

## 3. Admit in order, never skip

Walk the queue and admit each request while it fits: `need <= spare`, and fewer than `max_running`
requests would be running. The first request that does not fit ends admission for this step. Do not skip
ahead to smaller requests behind it: skipping starves long prompts, and finance has the tickets to prove it.

## 4. Rescue a waiting interactive request

If admission stopped at a request X that is interactive by tier (a promoted batch request does not count)
and X has waited `step - X.arrival >= rescue_after` steps, X may preempt **running batch requests**: those
still running after rule 1, in victim order. Only if preempting all of them would make X fit; then preempt
them one at a time, stopping as soon as X fits, and admit X. Otherwise preempt nothing for X. Either way,
admission ends for this step.

Preempting a request gives back its `held` blocks and its slot, and it no longer needs its `need`. A
request preempted this step is not in `waiting`; the engine queues it again next step with its original
`arrival`.

## Worked examples

`config = {"max_running": 4, "starve_after": 20, "rescue_after": 3}`, step 10.

1. Running a (batch, admitted 5, need 2, held 6), b (interactive, admitted 7, need 1, held 4);
   free 1. Needs 3 > 1: preempt a (batch first); spare = 1 + 6 - 1 = 6. Waiting c (interactive, arrived 9,
   need 3), d (batch, arrived 2, need 2): admit c (spare 3), admit d (spare 1).
   Result `{"preempt": ["a"], "admit": ["c", "d"]}`.
2. Running a (batch, admitted 1, need 0, held 5); free 2. Waiting e (interactive, arrived 6, need 4),
   f (interactive, arrived 8, need 1). e does not fit (4 > 2) and admission stops: f is not admitted. e has
   waited 4 >= 3 steps: preempting a would give spare 7, enough: preempt a, admit e.
   Result `{"preempt": ["a"], "admit": ["e"]}`.
3. As 2 but e arrived at step 9. Now f (arrived 8) is first in the queue and fits: admit f (spare 1). e
   does not fit, and it has waited only 1 step, so no rescue. Result `{"preempt": [], "admit": ["f"]}`.
