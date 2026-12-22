import numpy as np


def solve(start, move, emit, seen):
    with np.errstate(divide="ignore"):
        start, move, emit = np.log(start), np.log(move), np.log(emit)
    score = start + emit[:, seen[0]]
    back = []
    for o in seen[1:]:
        options = score[:, None] + move
        back.append(options.argmax(axis=0))
        score = options.max(axis=0) + emit[:, o]
    s = int(score.argmax())
    if score[s] == -np.inf:
        return [None, None]
    log_prob, path = float(score[s]), [s]
    for pointers in reversed(back):
        s = int(pointers[s])
        path.append(s)
    return [path[::-1], log_prob]
