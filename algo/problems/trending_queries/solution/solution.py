import heapq


def solve(log, now, window, k):
    count, last = {}, {}
    for t, query in log:
        if now - window < t <= now:
            count[query] = count.get(query, 0) + 1
            last[query] = max(last.get(query, t), t)
    return heapq.nsmallest(k, count, key=lambda q: (-count[q], -last[q], q))
