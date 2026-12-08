import random
import sys
from functools import lru_cache

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 8000, "cpp": 16, "rust": 16}


def _parse(pattern):
    # tree nodes: ("chr", c) ("any",) ("cat", [nodes]) ("alt", [nodes]) ("star", node)
    pos = 0

    def alternation():
        nonlocal pos
        options = [sequence()]
        while pos < len(pattern) and pattern[pos] == "|":
            pos += 1
            options.append(sequence())
        return options[0] if len(options) == 1 else ("alt", options)

    def sequence():
        items = []
        while pos < len(pattern) and pattern[pos] not in "|)":
            items.append(item())
        return ("cat", items)

    def item():
        nonlocal pos
        c = pattern[pos]
        pos += 1
        if c == "(":
            node = alternation()
            pos += 1
        elif c == ".":
            node = ("any",)
        else:
            node = ("chr", c)
        while pos < len(pattern) and pattern[pos] == "*":
            pos += 1
            node = ("star", node)
        return node

    return alternation()


def reference(pattern, lines):
    tree = _parse(pattern)
    out = []
    for line in lines:
        n = len(line)

        @lru_cache(maxsize=None)
        def ends(node, i):
            # every j such that node matches line[i:j]
            kind = node[0]
            if kind == "chr":
                return frozenset([i + 1]) if i < n and line[i] == node[1] else frozenset()
            if kind == "any":
                return frozenset([i + 1]) if i < n else frozenset()
            if kind == "alt":
                return frozenset().union(*(ends(o, i) for o in node[1]))
            if kind == "cat":
                current = {i}
                for part in node[1]:
                    current = set().union(*(ends(part, k) for k in current)) if current else set()
                return frozenset(current)
            reached, frontier = {i}, [i]      # star: fixpoint
            while frontier:
                k = frontier.pop()
                for j in ends(node[1], k):
                    if j not in reached:
                        reached.add(j)
                        frontier.append(j)
            return frozenset(reached)

        out.append(n in ends(_freeze(tree), 0))
    return out


def _freeze(node):
    kind = node[0]
    if kind in ("cat", "alt"):
        return (kind, tuple(_freeze(n) for n in node[1]))
    if kind == "star":
        return (kind, _freeze(node[1]))
    return node


ALPHABET = "ab01:-"


def _random_pattern(rng, depth=0):
    roll = rng.random()
    if depth > 3 or roll < 0.35:
        return rng.choice(ALPHABET + ".")
    if roll < 0.6:
        return "".join(_random_pattern(rng, depth + 1) for _ in range(rng.randint(2, 3)))
    if roll < 0.8:
        return "(" + "|".join(_random_pattern(rng, depth + 1) for _ in range(rng.randint(2, 3))) + ")"
    inner = _random_pattern(rng, depth + 1)
    return ("(" + inner + ")" if len(inner) > 1 else inner) + "*"


def _random_line(rng, pattern_rng_len):
    return "".join(rng.choice("ab01") for _ in range(rng.randint(0, pattern_rng_len)))


def _random_cases(seed, count, lines, name):
    rng = random.Random(seed)
    cases = []
    for k in range(count):
        pattern = _random_pattern(rng)
        cases.append({"_name": f"{name} {k + 1}", "pattern": pattern,
                      "lines": [_random_line(rng, 8) for _ in range(lines)]})
    return cases


def functional_cases():
    return [
        {"_name": "example", "pattern": "gpu(0|1)*:(oom|ecc)", "lines": ["gpu01:oom", "gpu:ecc", "gpu2:oom", "gpu0:oomx"]},
        {"_name": "empty pattern", "pattern": "", "lines": ["", "a"]},
        {"_name": "dot", "pattern": "a.c", "lines": ["abc", "a:c", "ac", "abcc"]},
        {"_name": "star of a group", "pattern": "(ab)*", "lines": ["", "ab", "abab", "aba", "ba"]},
        {"_name": "empty alternative", "pattern": "x(a|)y", "lines": ["xy", "xay", "xaay"]},
        {"_name": "double star", "pattern": "a**b", "lines": ["b", "aaab", "aba"]},
        {"_name": "nested", "pattern": "((a|b)*c|d)*", "lines": ["", "abcd", "dd", "abcabc", "abca", "cdc"]},
        {"_name": "dot star", "pattern": "err.*=5", "lines": ["err=5", "error code=5", "err=55", "rr=5"]},
        {"_name": "backtracking trap", "pattern": "(a|aa)*b", "lines": ["a" * 60, "a" * 61 + "b", "a" * 30 + "c"]},
        {"_name": "another trap", "pattern": "(a*)*(a|b)*c", "lines": ["ab" * 40, "ab" * 40 + "c"]},
    ] + _random_cases(7, 12, 30, "random")


def performance_case(seed: int = 0):
    rng = random.Random(seed)
    patterns = ["(a|aa)*b", "(a*)*(a|b)*c", "(x|y|xy)*(z|xz)", "w=(1|2|3|4)*:(ok|fail)", "(.*)*z", "k8s/(node|pod)-(0|1|2)*/.*"]
    pattern = patterns[seed % len(patterns)]
    lines = []
    for k in range(300):
        if k % 2:
            lines.append("a" * rng.randint(300, 400))
        else:
            lines.append("".join(rng.choice("axyz12=:k8s/nodepo-") for _ in range(rng.randint(300, 400))))
    return {"_name": "perf", "pattern": pattern, "lines": lines}


def build() -> Problem:
    return Problem(
        slug="log_pattern_match",
        title="Filter log lines without catastrophic backtracking",
        difficulty="hard",
        summary="Regular expressions by NFA simulation (Thompson): parse the pattern, then track every state at once, O(m·n) per line.",
        params=["pattern", "lines"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["regular expressions", "nfa", "automata", "strings"],
    )
