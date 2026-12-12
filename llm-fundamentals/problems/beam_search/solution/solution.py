def solve(
    start: list[float],
    trans: list[list[float]],
    length: int,
    width: int,
) -> list[float | list[int]]:
    beams = sorted(((s, [j]) for j, s in enumerate(start)), key=lambda b: (-b[0], b[1]))[:width]
    for _ in range(length - 1):
        cand = [(s + trans[seq[-1]][j], seq + [j]) for s, seq in beams for j in range(len(start))]
        beams = sorted(cand, key=lambda b: (-b[0], b[1]))[:width]
    score, seq = beams[0]
    return [seq, score]
