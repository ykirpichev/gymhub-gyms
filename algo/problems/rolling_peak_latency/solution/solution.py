from collections import deque


def solve(times, latencies, window):
    out, dq = [], deque()
    for i, (t, lat) in enumerate(zip(times, latencies)):
        while dq and latencies[dq[-1]] <= lat:
            dq.pop()
        dq.append(i)
        while times[dq[0]] <= t - window:
            dq.popleft()
        out.append(latencies[dq[0]])
    return out
