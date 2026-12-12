def solve(aggregates: list[int], status: str) -> list[list[int]]:
    inclusive, total = [], 0
    for a in aggregates:
        total += a
        inclusive.append(total)
    prefixes, looks = [], []
    for i in range(len(aggregates)):
        acc, n, j = 0, 0, i - 1
        while j >= 0:
            n += 1
            if status[j] == "P":
                acc += inclusive[j]
                break
            acc += aggregates[j]
            j -= 1
        prefixes.append(acc)
        looks.append(n)
    return [prefixes, looks]
