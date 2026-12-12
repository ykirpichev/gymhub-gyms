def solve(
    centroids: list[list[float]],
    vectors: list[list[float]],
    assign: list[int],
    query: list[float],
    nprobe: int,
    k: int,
) -> list[int]:
    def dist(c):
        return sum((a - b) ** 2 for a, b in zip(c, query))

    cells = sorted(range(len(centroids)), key=lambda c: (dist(centroids[c]), c))[:nprobe]
    probed = set(cells)
    cand = [i for i in range(len(vectors)) if assign[i] in probed]
    score = {i: sum(a * b for a, b in zip(vectors[i], query)) for i in cand}
    cand.sort(key=lambda i: (-score[i], i))
    return cand[:k]
