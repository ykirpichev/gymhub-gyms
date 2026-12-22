import numpy as np


def solve(probs, source):
    P, source = np.asarray(probs, float), np.asarray(source, float)

    def correct(mix):
        ratio = np.divide(mix, source, out=np.zeros_like(source), where=source > 0)
        q = P * ratio
        return q / q.sum(axis=1, keepdims=True)

    mix = source.copy()
    for _ in range(100_000):
        new = correct(mix).mean(axis=0)
        done = np.max(np.abs(new - mix)) <= 1e-12
        mix = new
        if done:
            break
    changed = int(np.sum(correct(mix).argmax(axis=1) != P.argmax(axis=1)))
    return [mix.tolist(), changed]
