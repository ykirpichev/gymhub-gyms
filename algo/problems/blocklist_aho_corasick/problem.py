import random
from collections import deque

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 600, "cpp": 35, "rust": 35}


def reference(text, patterns):
    goto = [{}]
    end = []
    for p in patterns:
        node = 0
        for ch in p:
            nxt = goto[node].get(ch)
            if nxt is None:
                nxt = len(goto)
                goto[node][ch] = nxt
                goto.append({})
            node = nxt
        end.append(node)
    fail = [0] * len(goto)
    order = []
    queue = deque(goto[0].values())
    while queue:
        u = queue.popleft()
        order.append(u)
        for ch, v in goto[u].items():
            f = fail[u]
            while f and ch not in goto[f]:
                f = fail[f]
            fail[v] = goto[f].get(ch, 0) if goto[f].get(ch, 0) != v else 0
            queue.append(v)
    hits = [0] * len(goto)
    node = 0
    for ch in text:
        while node and ch not in goto[node]:
            node = fail[node]
        node = goto[node].get(ch, 0)
        hits[node] += 1
    for v in reversed(order):
        hits[fail[v]] += hits[v]
    return [hits[e] for e in end]


def _case(seed, n, k, max_len, alphabet, name):
    rng = random.Random(seed)
    text = "".join(rng.choice(alphabet) for _ in range(n))
    patterns = []
    for _ in range(k):
        length = rng.randint(1, max_len)
        if text and rng.random() < 0.6 and length <= len(text):
            start = rng.randrange(len(text) - length + 1)
            patterns.append(text[start:start + length])     # surely occurs
        else:
            patterns.append("".join(rng.choice(alphabet) for _ in range(length)))
    return {"_name": name, "text": text, "patterns": patterns}


def functional_cases():
    return [
        {"_name": "example", "text": "abababcab", "patterns": ["ab", "bab", "abc", "c", "ab", "d"]},
        {"_name": "empty text", "text": "", "patterns": ["a", "bc"]},
        {"_name": "pattern longer than the text", "text": "abc", "patterns": ["abcd", "abc"]},
        {"_name": "one letter repeated", "text": "aaaaaa", "patterns": ["a", "aa", "aaa", "aaaaaaa"]},
        {"_name": "nested suffixes", "text": "xyzyzxyz", "patterns": ["z", "yz", "xyz", "zyz", "zx"]},
        {"_name": "fall back several times", "text": "aabaabaaab", "patterns": ["aab", "aaab", "abaa", "baab", "b"]},
        _case(1, 30, 8, 4, "ab", "random binary text"),
        _case(2, 300, 40, 6, "abc", "random 3 letters"),
        _case(3, 5000, 500, 8, "acgt", "random 4 letters"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 200_000, 20_000, 10, "acgt", "perf")


def build() -> Problem:
    return Problem(
        slug="blocklist_aho_corasick",
        title="Scanning output against a blocklist (Aho-Corasick)",
        difficulty="hard",
        summary="A trie of all patterns with failure links scans the text once; counts flow up the failure tree, so every pattern's count costs nothing extra.",
        params=["text", "patterns"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "Aho-Corasick", "trie"],
    )
