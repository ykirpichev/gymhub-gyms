import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2000, "cpp": 90, "rust": 90}


def reference(jobs, gpus, fits):
    adj = [[] for _ in range(jobs)]
    for j, g in fits:
        adj[j].append(g)
    gpu_of = [-1] * jobs
    job_of = [-1] * gpus
    for j in range(jobs):
        for g in adj[j]:
            if job_of[g] == -1:
                gpu_of[j], job_of[g] = g, j
                break
    INF = float("inf")
    while True:
        dist = [INF] * jobs
        queue = deque(j for j in range(jobs) if gpu_of[j] == -1)
        for j in queue:
            dist[j] = 0
        found = False
        while queue:
            j = queue.popleft()
            for g in adj[j]:
                k = job_of[g]
                if k == -1:
                    found = True
                elif dist[k] == INF:
                    dist[k] = dist[j] + 1
                    queue.append(k)
        if not found:
            break
        it = [0] * jobs
        for start in range(jobs):
            if gpu_of[start] != -1:
                continue
            stack = [start]
            while stack:
                j = stack[-1]
                if it[j] == len(adj[j]):
                    dist[j] = INF
                    stack.pop()
                    continue
                g = adj[j][it[j]]
                it[j] += 1
                k = job_of[g]
                if k == -1:
                    for jj in stack:
                        gg = adj[jj][it[jj] - 1]
                        gpu_of[jj], job_of[gg] = gg, jj
                    break
                if dist[k] == dist[j] + 1:
                    stack.append(k)
    return sum(1 for g in gpu_of if g != -1)


def _random_case(seed, jobs, gpus, m, name):
    rng = random.Random(seed)
    return {"_name": name, "jobs": jobs, "gpus": gpus, "fits": [[rng.randrange(jobs), rng.randrange(gpus)] for _ in range(m)]}


def _chains(n):
    # job i fits GPU i and GPU i+1, listed so that greedy grabs GPU i+1: the last job must push every other job back.
    fits = []
    for i in range(n):
        if i + 1 < n:
            fits.append([i, i + 1])
        fits.append([i, i])
    fits.append([n, 0])
    return {"_name": f"one long chain n={n}", "jobs": n + 1, "gpus": n, "fits": fits}


def _perf(seed, n, m, name):
    rng = random.Random(seed)
    perm = list(range(n))
    rng.shuffle(perm)
    fits = [[j, perm[j]] for j in range(n)]  # a perfect matching exists
    fits += [[rng.randrange(n), rng.randrange(n)] for _ in range(m - n)]
    rng.shuffle(fits)
    return {"_name": name, "jobs": n, "gpus": n, "fits": fits}


def functional_cases():
    return [
        {"_name": "example", "jobs": 3, "gpus": 3, "fits": [[0, 0], [0, 1], [1, 0], [2, 1], [2, 2]]},
        {"_name": "more jobs than GPUs", "jobs": 4, "gpus": 3, "fits": [[0, 0], [0, 1], [1, 0], [2, 1], [2, 2], [3, 2]]},
        {"_name": "one job, one GPU", "jobs": 1, "gpus": 1, "fits": [[0, 0]]},
        {"_name": "no fits", "jobs": 3, "gpus": 2, "fits": []},
        {"_name": "duplicate pairs", "jobs": 2, "gpus": 2, "fits": [[0, 1], [0, 1], [1, 1]]},
        {"_name": "greedy trap", "jobs": 3, "gpus": 3, "fits": [[0, 0], [0, 1], [1, 0], [2, 1], [2, 2], [1, 2]]},
        {"_name": "more GPUs than jobs", "jobs": 2, "gpus": 5, "fits": [[0, 4], [1, 4], [1, 3]]},
        _chains(8),
        _chains(3000),
        _random_case(1, 6, 5, 9, "random 6x5"),
        _random_case(2, 30, 30, 60, "random 30x30"),
        _perf(3, 2000, 7000, "perfect matching hidden, n=2000"),
    ]


def performance_case(seed: int = 0):
    return _perf(seed, 30_000, 150_000, "perf")


def build() -> Problem:
    return Problem(
        slug="gpu_job_matching",
        title="Placing jobs on compatible GPUs (bipartite matching)",
        difficulty="hard",
        summary="Augmenting paths in a bipartite graph, then Hopcroft-Karp: as many jobs as possible, each on its own compatible GPU.",
        params=["jobs", "gpus", "fits"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "bipartite matching", "Hopcroft-Karp"],
    )
