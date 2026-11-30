def solve(bids, pctrs, n_slots, reserve):
    eligible = [i for i in range(len(bids)) if bids[i] >= reserve]
    eligible.sort(key=lambda i: (-bids[i] * pctrs[i], i))
    out = []
    for s in range(min(n_slots, len(eligible))):
        ad = eligible[s]
        if s + 1 < len(eligible):
            nxt = eligible[s + 1]
            price = max(reserve, bids[nxt] * pctrs[nxt] / pctrs[ad])
        else:
            price = reserve
        out.append([ad, price])
    return out
