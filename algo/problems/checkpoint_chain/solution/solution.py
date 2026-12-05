import bisect


def solve(losses):
    n = len(losses)
    longest, tails = [0] * n, []
    for i in range(n - 1, -1, -1):
        pos = bisect.bisect_left(tails, losses[i])
        if pos == len(tails):
            tails.append(losses[i])
        else:
            tails[pos] = losses[i]
        longest[i] = pos + 1
    need, bound, i, chain = len(tails), float("inf"), 0, []
    while need:
        while longest[i] < need or losses[i] >= bound:
            i += 1
        chain.append(i)
        bound, need, i = losses[i], need - 1, i + 1
    return chain
