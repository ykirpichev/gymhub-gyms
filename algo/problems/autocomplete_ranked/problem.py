import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 2500, "cpp": 250, "rust": 250}


def reference(vocab, prefixes, k):
    totals = {}
    for word, count in vocab:
        totals[word] = totals.get(word, 0) + count
    # Insert words best-first; every trie node keeps the first k words that pass through it.
    # A node is a dict of child letters; the key "" holds the node's top-k list.
    root = {"": []}
    for word in sorted(totals, key=lambda w: (-totals[w], w)):
        node = root
        if len(node[""]) < k:
            node[""].append(word)
        for ch in word:
            node = node.setdefault(ch, {"": []})
            if len(node[""]) < k:
                node[""].append(word)
    out = []
    for prefix in prefixes:
        node = root
        for ch in prefix:
            node = node.get(ch)
            if node is None:
                break
        out.append(list(node[""]) if node is not None else [])
    return out


LETTERS = "etaoinshrdlcum"


def _random_case(seed, n_words, n_prefixes, k, name):
    rng = random.Random(seed)
    vocab = []
    for _ in range(n_words):
        word = "".join(rng.choice(LETTERS) for _ in range(rng.randint(1, 8)))
        vocab.append([word, rng.randint(1, 1000)])
    words = [w for w, _ in vocab]
    prefixes = []
    for _ in range(n_prefixes):
        w = rng.choice(words)
        prefixes.append(w[: rng.randint(0, len(w))] if rng.random() < 0.9 else "zz")
    return {"_name": name, "vocab": vocab, "prefixes": prefixes, "k": k}


def functional_cases():
    return [
        {
            "_name": "example",
            "vocab": [["transformer", 90], ["triton", 120], ["tensor", 300], ["token", 300], ["tokenizer", 45], ["torch", 500], ["train", 200]],
            "prefixes": ["t", "to", "tr", "tri", "x"],
            "k": 3,
        },
        {"_name": "empty vocabulary", "vocab": [], "prefixes": ["a", ""], "k": 2},
        {"_name": "empty prefix matches every word", "vocab": [["b", 1], ["a", 1], ["c", 5]], "prefixes": [""], "k": 2},
        {"_name": "duplicates add up", "vocab": [["gpu", 3], ["gpt", 5], ["gpu", 4]], "prefixes": ["gp"], "k": 2},
        {"_name": "tie on count: string order", "vocab": [["adam", 7], ["adagrad", 7], ["adamw", 7]], "prefixes": ["ada", "adam"], "k": 3},
        {"_name": "a word is a prefix of itself", "vocab": [["rope", 2], ["ropes", 9]], "prefixes": ["rope", "ropes", "ropess"], "k": 1},
        {"_name": "k larger than the matches", "vocab": [["moe", 1], ["mode", 2]], "prefixes": ["mo"], "k": 10},
        _random_case(1, 200, 60, 3, "random 200 words"),
        _random_case(2, 5000, 2000, 5, "random 5000 words"),
    ]


def performance_case(seed: int = 0):
    return _random_case(seed, 60_000, 60_000, 5, "perf")


def build() -> Problem:
    return Problem(
        slug="autocomplete_ranked",
        title="Autocomplete ranked by popularity",
        difficulty="hard",
        summary="Top-k popular completions per prefix: a trie with a cached top-k at each node, or a range query over the sorted words.",
        params=["vocab", "prefixes", "k"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["trie", "heap", "strings"],
    )
