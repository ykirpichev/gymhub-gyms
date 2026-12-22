# The hidden state behind a sequence

```python
import math

states = ["walking", "driving"]
start = [0.5, 0.5]
move = [[0.9, 0.1], [0.1, 0.9]]                        # people keep doing what they do
emit = {"slow": [0.8, 0.3], "fast": [0.2, 0.7]}        # P(speed | state)

seen = ["fast", "fast", "slow", "fast"]
score = [math.log(start[s] * emit[seen[0]][s]) for s in (0, 1)]
paths = [[0], [1]]
for speed in seen[1:]:
    options = [[score[a] + math.log(move[a][b]) for a in (0, 1)] for b in (0, 1)]
    best = [max((0, 1), key=lambda a: options[b][a]) for b in (0, 1)]
    paths = [paths[best[b]] + [b] for b in (0, 1)]
    score = [options[b][best[b]] + math.log(emit[speed][b]) for b in (0, 1)]

print([states[s] for s in paths[score.index(max(score))]])
```

The program prints `['driving', 'driving', 'driving', 'driving']`.

On its own, `slow` looks like walking. A car waiting at a light is the better explanation, because switching twice costs more than one unlikely speed. A **hidden Markov model** has three tables: the start, the transitions between hidden states and the emission of an observation from a state.

**Viterbi** finds the most likely *path*. The best path into state `b` at time `t` extends the best path into some state at `t − 1`, so it is enough to keep one path per state. **Forward-backward** sums over all paths instead and gives the probability of each state at each time. Picking the top state at every step from it can produce a path with an impossible transition.
