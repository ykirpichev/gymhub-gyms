#### The idea
Four samplers, one shared random generator:

- **With replacement:** `k` independent `randrange(n)` draws.
- **Without replacement:** `rng.sample(range(n), k)`, a partial Fisher-Yates shuffle, so every `k`-subset is equally
  likely.
- **Weighted:** inverse-CDF sampling. Draw `u · total` and walk the running sum until it passes `u · total`; a zero
  weight never owns any interval, so it is never drawn.
- **Stratified:** give each class a quota by the largest-remainder method (floor of `k·n_c/n`, then the leftover
  slots to the largest remainders), and sample that many without replacement inside each class.

#### A solution
```python
from collections import Counter, defaultdict
import math
import random
from typing import Literal


SamplingMode = Literal["uniform_with_replacement", "uniform_without_replacement", "weighted", "stratified"]


Label = int | str


_MODES = ("uniform_with_replacement", "uniform_without_replacement", "weighted", "stratified")


def solve(
    n: int,
    k: int,
    mode: SamplingMode,
    seed: int,
    weights: list[float] | None,
    labels: list[int | str] | None,
) -> list[int]:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("n must be a non-negative integer")
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("k must be a non-negative integer")
    if mode not in _MODES:
        raise ValueError(f"unknown mode {mode!r}")
    if k > 0 and n == 0:
        raise ValueError("cannot draw from an empty population")
    if mode in ("uniform_without_replacement", "stratified") and k > n:
        raise ValueError("k exceeds n for a sample without replacement")
    if mode == "weighted":
        _check_weights(n, k, weights)
    if mode == "stratified" and (not isinstance(labels, (list, tuple)) or len(labels) != n):
        raise ValueError("labels must have one label per index")
    if k == 0:
        return []
    rng = random.Random(seed)
    if mode == "uniform_with_replacement":
        return [rng.randrange(n) for _ in range(k)]
    if mode == "uniform_without_replacement":
        return rng.sample(range(n), k)
    if mode == "weighted":
        assert weights is not None
        return [_draw_weighted(rng, weights) for _ in range(k)]
    assert labels is not None
    return _stratified(n, k, rng, labels)


def _check_weights(n: int, k: int, weights: list[float] | None) -> None:
    if not isinstance(weights, (list, tuple)) or len(weights) != n:
        raise ValueError("weights must have one number per index")
    total = 0.0
    for weight in weights:
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
            raise ValueError("weights must be non-negative")
        total += float(weight)
    if k > 0 and total <= 0:
        raise ValueError("weights must sum to a positive number")


def _draw_weighted(rng: random.Random, weights: list[float]) -> int:
    total = math.fsum(float(weight) for weight in weights)
    ticket = rng.random() * total
    running = 0.0
    last = 0
    for index, weight in enumerate(weights):
        if weight <= 0:
            continue
        last = index
        running += float(weight)
        if ticket < running:
            return index
    return last


def _stratified(n: int, k: int, rng: random.Random, labels: list[Label]) -> list[int]:
    groups = defaultdict(list)
    for index, label in enumerate(labels):
        groups[label].append(index)
    quotas = _quotas(labels, k)
    picked = []
    for label in sorted(groups):
        items = groups[label][:]
        rng.shuffle(items)
        picked.extend(items[:quotas[label]])
    return picked


def _quotas(labels: list[Label], k: int) -> dict[Label, int]:
    n = len(labels)
    counts = Counter(labels)
    order = sorted(counts)
    floors = [(k * counts[label]) // n for label in order]
    remainders = [(k * counts[label]) % n for label in order]
    left = k - sum(floors)
    rank = sorted(range(len(order)), key=lambda i: (-remainders[i], str(order[i])))
    for i in rank[:left]:
        floors[i] += 1
    return {order[i]: floors[i] for i in range(len(order))}
```

#### What it costs
Uniform draws are `O(k)`. This weighted draw is `O(n)` per draw, `O(n·k)` total. For many draws, build the cumulative
sum once and binary-search it (`O(n + k log n)`), or build Walker's **alias table** once for `O(1)` per draw. Stratified
sampling is `O(n)` to group and shuffle.

#### Pitfalls
- `rng.choice(range(n))` in a loop for "without replacement", which repeats indices.
- Weighted sampling by normalising weights and then comparing `u` to each weight separately instead of to the running
  sum.
- Rounding each class quota with `round()`, so the total is `k ± 1`.
- Reaching for the module-level `random` functions, so the seed does not control the result.

#### Follow-up answers

- **When does over-sampling the minority class hurt?** Repeated copies let the model memorize a few minority rows, and the predicted probabilities become too high. If you copy before splitting, the same row lands in training and test.
- **How do you correct predicted probabilities after training on a resampled dataset?** If only a fraction `r` of the negatives was kept, the odds were multiplied by `1 / r`. Undo it with `p = r·p' / (1 - p' + r·p')`.
- **How would you sample a fixed fraction of a stream with stratification?** Hash a stable key and keep the row when the hash falls below the fraction, with a separate fraction for each stratum. This needs no state and gives the same answer on every run.
