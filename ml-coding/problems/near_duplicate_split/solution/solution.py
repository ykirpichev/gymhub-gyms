import math
from collections import Counter, defaultdict


def shingles(text: str) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < 3:
        return {tuple(words)}
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def solve(docs: list[str], threshold: float, test_fraction: float) -> tuple[list[int], list[int]]:
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, ...], list[int]] = defaultdict(list)
    sizes: list[int] = []
    for i, text in enumerate(docs):
        mine = shingles(text)
        shared = Counter(j for s in mine for j in seen[s])
        for j, common in shared.items():
            if common / (len(mine) + sizes[j] - common) >= threshold:
                a, b = find(i), find(j)
                parent[max(a, b)] = min(a, b)
        for s in mine:
            seen[s].append(i)
        sizes.append(len(mine))

    groups = [find(i) for i in range(len(docs))]
    members: dict[int, list[int]] = defaultdict(list)
    for i, root in enumerate(groups):
        members[root].append(i)
    room = math.floor(test_fraction * len(docs))
    test: list[int] = []
    for root in sorted(members, key=lambda r: (-len(members[r]), r)):
        if len(test) + len(members[root]) <= room:
            test += members[root]
    return groups, sorted(test)
