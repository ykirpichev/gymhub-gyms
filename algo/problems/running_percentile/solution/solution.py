import heapq


def solve(stream, p):
    low, high, out = [], [], []
    for n, x in enumerate(stream, start=1):
        if low and x <= -low[0]:
            heapq.heappush(low, -x)
        else:
            heapq.heappush(high, x)
        r = (p * n + 99) // 100
        while len(low) > r:
            heapq.heappush(high, -heapq.heappop(low))
        while len(low) < r:
            heapq.heappush(low, -heapq.heappop(high))
        out.append(-low[0])
    return out
