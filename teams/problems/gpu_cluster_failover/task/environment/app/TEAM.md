# Incident: two jobs, one GPU

Our GPU cluster's scheduler runs as two replicas for availability: one leads, the other takes over when
the leader's lease runs out. Last month the leader stalled in a long garbage-collection pause, the other
replica took over, and when the old leader woke up its queued commands still reached the machines: a
training run was killed by an "unbind" from a scheduler that no longer led, and two jobs were bound to the
same GPU for a minute. The same week a 16-GPU job was split across racks (it crawled), small jobs
fragmented every machine, and a team under its guaranteed quota waited behind borrowers for hours.

Four modules, four owners. Each module's docstring is its contract.

| Part | File | Symptom | Kind of work |
|---|---|---|---|
| `lease` | `gpusched/lease.py` | a stalled leader keeps acting; two leaders at once after a race | distributed systems: compare-and-set, clocks, fencing tokens |
| `node` | `gpusched/node.py` | machines obey stale leaders; half-bound gangs | exact: fencing, all-or-nothing, idempotent retries |
| `placement` | `gpusched/placement.py` | jobs straddle racks; machines fragment | **judgment**: `PLACEMENT.md` is the spec |
| `quota` | `gpusched/quota.py` | teams under their guarantee starve; borrowers below theirs get preempted | exact, but think about fairness |

`sim/` (the cluster, the replicas, the network, the coordination store) and `checks.py` are shared:
nobody owns them and the fix is not in them. The hidden check uses its own copies.

## How you are scored

- Each part, 0.2: its module alone, through its contract, against the verifier's reference, on hidden
  cases.
- The system, 0.2: whole cluster runs on hidden seeds (60 to 80 jobs, three teams, two replicas with
  skewed clocks and four long pauses). Every job's outcome, every leader change, what the machines refused,
  and what is left bound must match the reference, every job must finish, and no machine may end up holding
  GPUs for a job that is not running there. Runs only once every part passes.

`python3 check.py` runs the public cases; `python3 check.py lease node` only those parts.

## Interfaces between parts

They meet in `sim/cluster.py`:

- The leader acts only while `lease.still_leader` says so, and stamps every command with its `lease`
  token; a new leader first sends a `fence` to every machine. `node` must refuse anything older.
- `placement` gets the leader's view of free GPUs; `quota.victims` decides who to preempt, and the
  leader only preempts if `placement` can then really place the job. A quota that picks the wrong victims
  makes placement fail, and the other way round.
- `node.jobs()` is how the leader finds lost binds and orphans to clean up after a failover.

## Working as a team of people and agents

node and quota are exact and well specified: give them to agents with the docstring as the brief. lease
is short but subtle (read, decide, compare-and-set; the skew margin): pair an agent with a person who
reviews it. placement is a policy with worked examples: a person should own or approve it. Review every
merge: plausible "optimisations" that break a contract do get proposed. Keep to your own file, merge
often, and run `python3 check.py` on the merged tree.
