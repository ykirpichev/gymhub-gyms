import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 500, "cpp": 70, "rust": 70}


def reference(text, queries):
    children = [{}]
    count = [0]
    n = len(text)
    for i in range(n):
        node = 0
        for j in range(i, n):
            ch = text[j]
            nxt = children[node].get(ch)
            if nxt is None:
                nxt = len(children)
                children[node][ch] = nxt
                children.append({})
                count.append(0)
            node = nxt
            count[node] += 1
    counts = []
    for q in queries:
        node = 0
        for ch in q:
            node = children[node].get(ch, -1)
            if node == -1:
                break
        counts.append(0 if node == -1 else count[node])
    return {"distinct": len(children) - 1, "counts": counts}


def _case(seed, n, q, alphabet, max_q, name):
    rng = random.Random(seed)
    text = "".join(rng.choice(alphabet) for _ in range(n))
    queries = []
    for _ in range(q):
        length = rng.randint(1, max_q)
        if rng.random() < 0.6 and length <= n:
            s = rng.randrange(n - length + 1)
            queries.append(text[s:s + length])
        else:
            queries.append("".join(rng.choice(alphabet) for _ in range(length)))
    return {"_name": name, "text": text, "queries": queries}


def functional_cases():
    return [
        {"_name": "example", "text": "banana", "queries": ["ana", "na", "ban", "nab", "a"]},
        {"_name": "one letter", "text": "x", "queries": ["x", "xx", "y"]},
        {"_name": "one letter repeated", "text": "aaaaa", "queries": ["a", "aa", "aaaaa", "aaaaaa", "b"]},
        {"_name": "all letters different", "text": "abcdef", "queries": ["abcdef", "cde", "fa", "f"]},
        {"_name": "query longer than the text", "text": "abab", "queries": ["ababa", "abab", "bab"]},
        _case(1, 20, 30, "ab", 5, "random binary n=20"),
        _case(2, 200, 300, "abc", 8, "random n=200"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 600, 50_000, "abcdefghijklmnopqrstuvwxyz", 12, "perf")


def build() -> Problem:
    return Problem(
        slug="prompt_suffix_trie",
        title="Substring lookups in a prompt (suffix trie)",
        difficulty="medium",
        summary="Insert every suffix into a trie: each node is a distinct substring, and a counter per node answers \"how often does this occur\" in O(|query|).",
        params=["text", "queries"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "suffix trie", "trie"],
    )
