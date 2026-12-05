from collections import deque


def solve(ops):
    duration = {name: d for name, d, _ in ops}
    deps = {name: list(ds) for name, _, ds in ops}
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
    while ready:
        name = ready.popleft()
        start = max((finish[d] for d in deps[name]), default=0)
        via[name] = min((d for d in deps[name] if finish[d] == start), default=None)
        finish[name] = start + duration[name]
        for u in users[name]:
            waiting[u] -= 1
            if waiting[u] == 0:
                ready.append(u)
    if len(finish) < len(duration):
        return [-1, []]
    if not finish:
        return [0, []]
    makespan = max(finish.values())
    node = min(n for n in finish if finish[n] == makespan)
    path = []
    while node is not None:
        path.append(node)
        node = via[node]
    return [makespan, path[::-1]]
