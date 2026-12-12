import math
from collections import Counter


def solve(docs: list[list[str]], query: list[str], k1: float, b: float) -> list[int]:
    n = len(docs)
    avgdl = sum(len(d) for d in docs) / n
    terms = sorted(set(query))
    df = {t: sum(1 for d in docs if t in d) for t in terms}
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = 0.0
        for t in terms:
            f = tf[t]
            if f == 0:
                continue
            idf = math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1)
            norm = 1 - b + b * len(d) / avgdl if avgdl > 0 else 1.0
            s += idf * f * (k1 + 1) / (f + k1 * norm)
        scores.append(s)
    order = [i for i in range(n) if scores[i] > 0]
    order.sort(key=lambda i: (-scores[i], i))
    return order
