from bisect import bisect_right
from collections import defaultdict


def solve(events, decisions, window, delay):
    by_card = defaultdict(list)
    for card, time, amount in events:
        by_card[card].append((time, amount))
    index = {}
    for card, rows in by_card.items():
        rows.sort()
        total = [0]
        for _, amount in rows:
            total.append(total[-1] + amount)
        index[card] = ([time for time, _ in rows], total)

    out = []
    for card, t in decisions:
        times, total = index.get(card, ([], [0]))
        end = bisect_right(times, t - delay)
        start = min(bisect_right(times, t - window), end)
        since = t - times[end - 1] if end else None
        out.append([end - start, total[end] - total[start], since])
    return out
