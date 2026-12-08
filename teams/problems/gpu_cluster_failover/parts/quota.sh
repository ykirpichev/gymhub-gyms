#!/bin/bash
# Part "quota": only for a team under its guarantee, never push a team below its own, most-over team first, newest job first.
set -e
cat > /app/gpusched/quota.py <<'PY'
"""Quota preemption (part: quota): when a team that is under its guarantee needs GPUs, which borrowed
jobs to preempt.

victims(running, guarantees, team, needed, free) -> list[str] | None
    running: [{"id", "team", "gpus", "started"}]; guarantees: {team: GPUs}; a team missing from it is
    guaranteed 0. `team` has a waiting job of `needed` GPUs; `free` GPUs are free in the cluster now.
    usage(T) = GPUs of T's running jobs.
    - If usage(team) + needed > guarantees[team]: the job is not covered by the guarantee: [].
    - If free >= needed: nothing to preempt: [].
    - Otherwise preempt one job at a time until free + freed >= needed. A job j of another team T may be
      taken only if usage(T) - j.gpus >= guarantees[T] (never push a team below its guarantee). Among
      those, take the one whose team is most over its guarantee (usage(T) - guarantees[T], largest; ties:
      smaller team name), then the most recently started (largest "started"; ties: larger id). Update
      usage after each one.
    - If the candidates run out before enough is freed: None (preempt nothing).
    Returns the ids in the order taken. A pure function.
"""


def victims(running, guarantees, team, needed, free):
    usage = {}
    for job in running:
        usage[job["team"]] = usage.get(job["team"], 0) + job["gpus"]
    if usage.get(team, 0) + needed > guarantees.get(team, 0) or free >= needed:
        return []
    left = [j for j in running if j["team"] != team]
    taken, freed = [], 0
    while free + freed < needed:
        candidates = [j for j in left if usage[j["team"]] - j["gpus"] >= guarantees.get(j["team"], 0)]
        if not candidates:
            return None
        over = {j["team"]: usage[j["team"]] - guarantees.get(j["team"], 0) for j in candidates}
        top = max(over.values())
        name = min(t for t, v in over.items() if v == top)
        job = max((j for j in candidates if j["team"] == name), key=lambda j: (j["started"], j["id"]))
        left.remove(job)
        taken.append(job["id"])
        usage[name] -= job["gpus"]
        freed += job["gpus"]
    return taken
PY
