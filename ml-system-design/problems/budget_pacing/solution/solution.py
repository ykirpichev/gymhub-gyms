def solve(budget, forecast, actual):
    remaining = float(budget)
    spends = []
    for h in range(len(forecast)):
        rest = sum(forecast[h:])
        p = 1.0 if rest <= 0 else min(1.0, remaining / rest)
        spend = min(remaining, p * actual[h])
        spends.append(spend)
        remaining -= spend
    return [spends, remaining]
