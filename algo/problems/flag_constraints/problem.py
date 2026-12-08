import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 250, "rust": 250}


def reference(n, clauses):
    N = 2 * n

    def node(lit):
        return 2 * (lit - 1) if lit > 0 else 2 * (-lit - 1) + 1

    adj = [[] for _ in range(N)]
    for a, b in clauses:
        x, y = node(a), node(b)
        adj[x ^ 1].append(y)
        adj[y ^ 1].append(x)
    index = [-1] * N
    low = [0] * N
    comp = [-1] * N
    pos = [0] * N
    on_stack = [False] * N
    stack, counter, ncomp = [], 0, 0
    for start in range(N):
        if index[start] != -1:
            continue
        index[start] = low[start] = counter
        counter += 1
        stack.append(start)
        on_stack[start] = True
        frames = [start]
        while frames:
            u = frames[-1]
            if pos[u] < len(adj[u]):
                v = adj[u][pos[u]]
                pos[u] += 1
                if index[v] == -1:
                    index[v] = low[v] = counter
                    counter += 1
                    stack.append(v)
                    on_stack[v] = True
                    frames.append(v)
                elif on_stack[v] and index[v] < low[u]:
                    low[u] = index[v]
            else:
                frames.pop()
                if frames and low[u] < low[frames[-1]]:
                    low[frames[-1]] = low[u]
                if low[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = ncomp
                        if w == u:
                            break
                    ncomp += 1
    result = []
    for i in range(n):
        if comp[2 * i] == comp[2 * i + 1]:
            return []
        result.append(comp[2 * i] < comp[2 * i + 1])
    return result


def compare(got, want, case):
    n, clauses = case["n"], case["clauses"]
    if want == []:
        assert got == [], f"no setting satisfies these rules, so the answer is [] (got a list of length {len(got) if isinstance(got, list) else '?'})"
        return
    assert isinstance(got, list) and got != [], "a satisfying setting exists, but you returned no setting"
    assert len(got) == n, f"expected {n} flags, got {len(got)}"
    assert all(isinstance(x, bool) for x in got), "every entry must be True or False"
    for a, b in clauses:
        ok_a = got[abs(a) - 1] if a > 0 else not got[abs(a) - 1]
        ok_b = got[abs(b) - 1] if b > 0 else not got[abs(b) - 1]
        assert ok_a or ok_b, f"rule [{a}, {b}] is broken by your setting"


def _planted(seed, n, m, name):
    rng = random.Random(seed)
    hidden = [rng.random() < 0.5 for _ in range(n)]
    clauses = []
    for _ in range(m):
        while True:
            a = rng.randint(1, n) * rng.choice((1, -1))
            b = rng.randint(1, n) * rng.choice((1, -1))
            if (hidden[abs(a) - 1] == (a > 0)) or (hidden[abs(b) - 1] == (b > 0)):
                break
        clauses.append([a, b])
    return {"_name": name, "n": n, "clauses": clauses}


def _random(seed, n, m, name):
    rng = random.Random(seed)
    return {"_name": name, "n": n, "clauses": [[rng.randint(1, n) * rng.choice((1, -1)), rng.randint(1, n) * rng.choice((1, -1))] for _ in range(m)]}




def functional_cases():
    return [
        {"_name": "example", "n": 3, "clauses": [[1, 2], [-1, 3], [-2, -3], [-1, -2]]},
        {"_name": "contradiction", "n": 1, "clauses": [[1, 1], [-1, -1]]},
        {"_name": "no rules", "n": 3, "clauses": []},
        {"_name": "tautology only", "n": 2, "clauses": [[2, -2]]},
        {"_name": "forced flag", "n": 2, "clauses": [[-2, -2], [1, 2]]},
        {"_name": "chain forces a contradiction", "n": 6, "clauses": [[-1, 2], [-2, 3], [-3, 4], [-4, 5], [-5, 6], [-6, -1], [1, 3], [-3, 1]]},
        {"_name": "chain that is fine", "n": 5, "clauses": [[-1, 2], [-2, 3], [-3, 4], [-4, 5], [-5, -1]]},
        {"_name": "exactly one of each pair", "n": 4, "clauses": [[1, 2], [-1, -2], [3, 4], [-3, -4], [-1, 3], [-4, 2]]},
        _random(1, 5, 12, "random n=5 m=12"),
        _random(2, 8, 10, "random n=8 m=10"),
        _random(3, 40, 90, "random n=40 m=90"),
        _planted(4, 40, 160, "planted n=40 m=160"),
        _planted(5, 3000, 8000, "planted n=3000"),
    ]


def performance_case(seed: int = 0):
    return _planted(seed, 100_000, 200_000, "perf")


def build() -> Problem:
    return Problem(
        slug="flag_constraints",
        title="Feature flag constraints (2-SAT)",
        difficulty="hard",
        summary="Turn \"a or b\" rules into an implication graph, find its strongly connected components, and read a valid flag setting off their order.",
        params=["n", "clauses"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        compare=compare,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["graphs", "2-SAT", "strongly connected components"],
    )
