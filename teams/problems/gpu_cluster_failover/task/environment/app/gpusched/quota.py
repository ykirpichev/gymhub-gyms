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
    if free >= needed:
        return []
    others = sorted((j for j in running if j["team"] != team), key=lambda j: j["started"])
    taken, freed = [], 0
    for job in others:
        if free + freed >= needed:
            break
        taken.append(job["id"])
        freed += job["gpus"]
    return taken if free + freed >= needed else None
