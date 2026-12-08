import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 300, "rust": 300}


def reference(ops):
    duration, deps = {}, {}
    for name, d, ds in ops:
        duration[name] = d
        deps[name] = list(ds)
    users = {name: [] for name in duration}
    waiting = {}
    for name, ds in deps.items():
        for d in ds:
            if d not in duration:
                return [-1, []]
            users[d].append(name)
        waiting[name] = len(ds)
    ready = deque(name for name in duration if waiting[name] == 0)
    finish, via = {}, {}
    done = 0
    while ready:
        name = ready.popleft()
        done += 1
        start = max((finish[d] for d in deps[name]), default=0)
        pick = min((d for d in deps[name] if finish[d] == start), default=None)
        finish[name] = start + duration[name]
        via[name] = pick
        for u in users[name]:
            waiting[u] -= 1
            if waiting[u] == 0:
                ready.append(u)
    if done < len(duration):
        return [-1, []]
    if not finish:
        return [0, []]
    makespan = max(finish.values())
    node = min(name for name in finish if finish[name] == makespan)
    path = []
    while node is not None:
        path.append(node)
        node = via[node]
    return [makespan, path[::-1]]


def _random_dag(seed, n, max_deps, max_duration, name, cycle=False):
    rng = random.Random(seed)
    names = [f"op{i:05d}" for i in range(n)]
    rng.shuffle(names)
    ops = []
    for i, name_i in enumerate(names):
        deps = rng.sample(names[:i], min(i, rng.randint(0, max_deps)))
        ops.append([name_i, rng.randint(0, max_duration), deps])
    if cycle:
        ops[0][2].append(names[-1])  # the first op now waits for the last: a cycle
    rng.shuffle(ops)
    return {"_name": name, "ops": ops}


def functional_cases():
    return [
        {
            "_name": "example",
            "ops": [["embed", 2, []], ["attn", 5, ["embed"]], ["mlp", 4, ["embed"]],
                    ["norm", 1, ["attn", "mlp"]], ["head", 3, ["norm"]], ["loss", 1, ["head", "embed"]]],
        },
        {"_name": "no ops", "ops": []},
        {"_name": "one op", "ops": [["only", 7, []]]},
        {"_name": "independent ops run in parallel", "ops": [["a", 3, []], ["b", 9, []], ["c", 9, []]]},
        {"_name": "tie between dependencies: smaller name", "ops": [["x", 4, []], ["w", 4, []], ["y", 1, ["x", "w"]]]},
        {"_name": "zero-duration ops", "ops": [["start", 0, []], ["sync", 0, ["start"]], ["work", 5, ["sync"]]]},
        {"_name": "cycle", "ops": [["a", 1, ["c"]], ["b", 1, ["a"]], ["c", 1, ["b"]], ["d", 1, []]]},
        {"_name": "unknown dependency", "ops": [["a", 1, []], ["b", 2, ["missing"]]]},
        {"_name": "self loop", "ops": [["a", 1, ["a"]]]},
        _random_dag(1, 40, 3, 9, "random DAG n=40"),
        _random_dag(2, 3000, 4, 100, "random DAG n=3000"),
        _random_dag(3, 500, 3, 20, "random graph with a cycle", cycle=True),
    ]


def performance_case(seed: int = 0):
    return _random_dag(seed, 100_000, 4, 1000, "perf")


def build() -> Problem:
    return Problem(
        slug="critical_path",
        title="Critical path of a compute graph",
        difficulty="medium",
        summary="Topological order with in-degree counts, longest finish times along it, and the chain of ops that sets the total time.",
        params=["ops"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "topological sort", "dynamic programming"],
    )
