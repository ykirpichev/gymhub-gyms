def solve(scores, fraud, amounts, review_cost, catch_rate, capacity):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    cost = sum(a for a, f in zip(amounts, fraud) if f)
    best = [None, cost, 0]
    for count, i in enumerate(order[:capacity], start=1):
        cost += review_cost - (catch_rate * amounts[i] if fraud[i] else 0)
        tied = count < len(order) and scores[order[count]] == scores[i]
        if not tied and cost < best[1] - 1e-9:
            best = [scores[i], cost, count]
    return best
