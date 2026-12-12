def solve(
    ranking_a: list[str],
    ranking_b: list[str],
    coins: list[bool],
    k: int,
    clicks: list[str],
) -> list[list[str] | str]:
    merged, team = [], {}
    na = nb = 0
    coin = iter(coins)

    def best(ranking):
        for d in ranking:
            if d not in team:
                return d
        return None

    while len(merged) < k:
        if na < nb:
            a_turn = True
        elif nb < na:
            a_turn = False
        else:
            a_turn = next(coin)
        first, second = (ranking_a, ranking_b) if a_turn else (ranking_b, ranking_a)
        d = best(first)
        is_a = a_turn
        if d is None:
            d = best(second)
            is_a = not a_turn
            if d is None:
                break
        merged.append(d)
        team[d] = "A" if is_a else "B"
        if is_a:
            na += 1
        else:
            nb += 1
    sa = sum(1 for c in clicks if team.get(c) == "A")
    sb = sum(1 for c in clicks if team.get(c) == "B")
    winner = "A" if sa > sb else "B" if sb > sa else "tie"
    return [merged, winner]
