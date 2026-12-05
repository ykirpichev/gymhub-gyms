def stages_needed(costs, limit):
    count, load = 1, 0
    for c in costs:
        if load + c > limit:
            count += 1
            load = 0
        load += c
    return count


def solve(costs, stages):
    lo, hi = max(costs), sum(costs)
    while lo < hi:
        mid = (lo + hi) // 2
        if stages_needed(costs, mid) <= stages:
            hi = mid
        else:
            lo = mid + 1
    sizes, i, n = [], 0, len(costs)
    for s in range(stages):
        later = stages - s - 1
        load, j = 0, i
        while j < n - later and load + costs[j] <= lo:
            load += costs[j]
            j += 1
        sizes.append(j - i)
        i = j
    return [lo, sizes]
