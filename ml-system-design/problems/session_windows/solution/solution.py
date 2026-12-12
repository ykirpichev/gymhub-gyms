def solve(events: list[list[int | str]], gap: int) -> list[list[int | str]]:
    by_user = {}
    for user, t in events:
        by_user.setdefault(user, []).append(t)
    out = []
    for user in sorted(by_user):
        ts = sorted(by_user[user])
        n, longest, start = 1, 0, ts[0]
        for prev, t in zip(ts, ts[1:]):
            if t - prev > gap:
                longest = max(longest, prev - start)
                n += 1
                start = t
        longest = max(longest, ts[-1] - start)
        out.append([user, n, longest])
    return out
