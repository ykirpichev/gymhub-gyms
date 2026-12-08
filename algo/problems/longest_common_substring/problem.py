import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 4000, "cpp": 180, "rust": 180}


def reference(a, b):
    # suffix automaton of a, then walk b through it keeping the current match length
    link, length, nxt = [-1], [0], [{}]
    last = 0
    for c in a:
        cur = len(length)
        length.append(length[last] + 1); link.append(-1); nxt.append({})
        p = last
        while p != -1 and c not in nxt[p]:
            nxt[p][c] = cur
            p = link[p]
        if p == -1:
            link[cur] = 0
        else:
            q = nxt[p][c]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(length)
                length.append(length[p] + 1); link.append(link[q]); nxt.append(dict(nxt[q]))
                while p != -1 and nxt[p].get(c) == q:
                    nxt[p][c] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur
    v = cur_len = best = 0
    for c in b:
        while v and c not in nxt[v]:
            v = link[v]
            cur_len = length[v]
        if c in nxt[v]:
            v = nxt[v][c]
            cur_len += 1
        if cur_len > best:
            best = cur_len
    return best


def _pair(seed, n, alphabet, plants, name):
    rng = random.Random(seed)
    a = [rng.choice(alphabet) for _ in range(n)]
    b = [rng.choice(alphabet) for _ in range(n)]
    for _ in range(plants):
        size = rng.randint(1, max(1, n // 20))
        piece = [rng.choice(alphabet) for _ in range(size)]
        i, j = rng.randrange(n - size + 1), rng.randrange(n - size + 1)
        a[i:i + size] = piece
        b[j:j + size] = piece
    return {"_name": name, "a": "".join(a), "b": "".join(b)}


def functional_cases():
    return [
        {"_name": "example", "a": "matmulkernel", "b": "fusedkernelop"},
        {"_name": "identical", "a": "attention", "b": "attention"},
        {"_name": "no common letter", "a": "abc", "b": "xyz"},
        {"_name": "one inside the other", "a": "ab", "b": "xxabxx"},
        {"_name": "single letters", "a": "q", "b": "q"},
        {"_name": "repeats", "a": "aaaaab", "b": "baaaa"},
        {"_name": "periodic", "a": "abab" * 50, "b": "ba" * 70 + "c"},
        _pair(1, 60, "ab", 1, "random two letters"),
        _pair(2, 5000, "abcd", 3, "random n=5000"),
    ]


def performance_case(seed: int = 0):
    return _pair(seed, 60000, "abcdefgh", 4, "perf")


def build() -> Problem:
    return Problem(
        slug="longest_common_substring",
        title="The longest passage two model outputs share",
        difficulty="hard",
        summary="Suffix trees with Ukkonen's online construction: a generalised suffix tree finds the longest common substring in linear time.",
        params=["a", "b"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "suffix tree", "ukkonen", "longest common substring"],
    )
