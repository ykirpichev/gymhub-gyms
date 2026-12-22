# Who gets credit for a prediction?

```python
from itertools import permutations

value = {"": 100, "a": 140, "b": 100, "ab": 180}       # model output when only these features are known


def shapley(feature):
    gains = []
    for order in permutations("ab"):
        before = "".join(sorted(order[:order.index(feature)]))
        after = "".join(sorted(before + feature))
        gains.append(value[after] - value[before])
    return sum(gains) / len(gains)


print({f: shapley(f) for f in "ab"})
```

The program prints `{'a': 60.0, 'b': 20.0}`.

The credit adds up to 80, the difference between knowing everything and knowing nothing. Feature `b` is worthless alone and still gets 20, half of what the two add together. **Shapley values** are the only attribution that adds up, treats equal features equally and gives nothing to a feature that never matters.

Global importance scores answer other questions, and each has a trap:

- **Impurity importance** (the default in many forests) sums the gain of a feature's splits on training data. It favours columns with many distinct values, even random IDs.
- **Permutation importance** shuffles a column of the validation set and measures the damage. If two columns carry the same signal, shuffling one does little damage, and both look useless.

All of them describe the model, not the world. A large value doesn't mean that changing the feature changes the outcome.
