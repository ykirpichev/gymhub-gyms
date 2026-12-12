def solve(count: int, events: list[list[int | str]]) -> list[int | list[bool]]:
    phase, arrivals, pending = 0, count, 0
    results = []
    for event in events:
        kind = event[0]
        if kind == "wait":
            results.append(phase % 2 != event[1])
            continue
        if kind == "arrive":
            arrivals -= 1
        elif kind == "expect":
            pending += event[1]
            continue
        else:
            pending -= event[1]
        if arrivals == 0 and pending == 0:
            phase += 1
            arrivals = count
    return [results, phase]
