def solve(allocs):
    events = []
    for start, end, size in allocs:
        events.append((start, size))
        events.append((end, -size))
    events.sort()
    live = peak = peak_time = 0
    i = 0
    while i < len(events):
        t = events[i][0]
        while i < len(events) and events[i][0] == t:
            live += events[i][1]
            i += 1
        if live > peak:
            peak, peak_time = live, t
    return [peak, peak_time]
