def solve(events: list[list[int | str]]) -> list[int] | None:
    first = {}
    for time_ms, node, term, role in events:
        if role != "leader":
            continue
        leader = first.setdefault(term, node)
        if leader != node:
            return [time_ms, term, leader, node]
    return None
