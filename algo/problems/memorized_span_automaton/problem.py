import random

from gymkit.spec import Problem

TIME_LIMIT_MS = {"python": 1200, "cpp": 70, "rust": 70}


def reference(doc, output):
    nxt = [{}]
    link = [-1]
    length = [0]
    last = 0
    for c in doc:
        cur = len(nxt)
        nxt.append({}); link.append(0); length.append(length[last] + 1)
        p = last
        while p != -1 and c not in nxt[p]:
            nxt[p][c] = cur
            p = link[p]
        if p != -1:
            q = nxt[p][c]
            if length[q] == length[p] + 1:
                link[cur] = q
            else:
                clone = len(nxt)
                nxt.append(dict(nxt[q])); link.append(link[q]); length.append(length[p] + 1)
                while p != -1 and nxt[p].get(c) == q:
                    nxt[p][c] = clone
                    p = link[p]
                link[q] = link[cur] = clone
        last = cur
    v = l = 0
    best, best_end = 0, -1
    for i, c in enumerate(output):
        while v and c not in nxt[v]:
            v = link[v]
            l = length[v]
        if c in nxt[v]:
            v = nxt[v][c]
            l += 1
        else:
            l = 0
        if l > best:
            best, best_end = l, i
    return output[best_end - best + 1:best_end + 1] if best else ""


def _case(seed, n, m, alphabet, passage, name):
    rng = random.Random(seed)
    doc = [rng.choice(alphabet) for _ in range(n)]
    out = [rng.choice(alphabet) for _ in range(m)]
    if passage:
        src = rng.randrange(n - passage)
        dst = rng.randrange(m - passage)
        out[dst:dst + passage] = doc[src:src + passage]
    return {"_name": name, "doc": "".join(doc), "output": "".join(out)}


def functional_cases():
    return [
        {"_name": "example", "doc": "thequickbrownfox", "output": "aquickbrowndogandaquickfox"},
        {"_name": "tie: earliest end in output", "doc": "abcd", "output": "xbcyab"},
        {"_name": "no common letter", "doc": "abc", "output": "xyz"},
        {"_name": "identical", "doc": "gradient", "output": "gradient"},
        {"_name": "output inside doc", "doc": "attentionisallyouneed", "output": "allyou"},
        {"_name": "doc inside output", "doc": "loss", "output": "thelossdiverged"},
        {"_name": "repeated letters", "doc": "aaaaab", "output": "baaab"},
        {"_name": "clones needed", "doc": "abcbcbcab", "output": "cbcbab"},
        _case(1, 20, 20, "ab", 0, "random binary"),
        _case(2, 300, 300, "abc", 12, "random n=300 with a passage"),
        _case(3, 5000, 5000, "abcdefgh", 60, "random n=5000 with a passage"),
    ]


def performance_case(seed: int = 0):
    return _case(seed, 100_000, 100_000, "abcdefghijklmnop", 300, "perf")


def build() -> Problem:
    return Problem(
        slug="memorized_span_automaton",
        title="Longest memorized span (suffix automaton)",
        difficulty="hard",
        summary="Build the suffix automaton of a document, then stream the model output through it: the longest common substring in linear time.",
        params=["doc", "output"],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=performance_case,
        time_limit_ms=TIME_LIMIT_MS,
        tags=["strings", "suffix automaton", "longest common substring"],
    )
