def solve(trace: list[list[int | str]]) -> list[list[int | str]]:
    hazards = []
    epoch = 0
    writers, readers = {}, {}

    def flush():
        for addr in sorted(set(writers) | set(readers)):
            w = writers.get(addr, set())
            r = readers.get(addr, set())
            if len(w) >= 2:
                hazards.append([epoch, addr, "write-write"])
            elif len(w) == 1 and (r - w):
                hazards.append([epoch, addr, "read-write"])

    for event in trace:
        if event[0] == "sync":
            flush()
            epoch += 1
            writers, readers = {}, {}
        else:
            kind, thread, addr = event
            (writers if kind == "w" else readers).setdefault(addr, set()).add(thread)
    flush()
    return hazards
