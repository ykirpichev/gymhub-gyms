# One split at a time

```python
def gini(labels):
    n = len(labels)
    return 1 - sum((labels.count(c) / n) ** 2 for c in set(labels))


age = [22, 25, 31, 38, 47, 52]
churn = ["yes", "yes", "no", "no", "no", "yes"]

parent = gini(churn)
for i in range(1, 6):
    left, right = churn[:i], churn[i:]                 # age is already sorted
    after = (len(left) * gini(left) + len(right) * gini(right)) / 6
    print(f"age < {(age[i - 1] + age[i]) / 2}: gain {parent - after:.3f}")
```

The program prints:

```text
age < 23.5: gain 0.100
age < 28.0: gain 0.250
age < 34.5: gain 0.056
age < 42.5: gain 0.000
age < 49.5: gain 0.100
```

A tree picks the feature and threshold with the largest drop in impurity, splits, and repeats in each child. The search is **greedy**: it takes the best split now and never reconsiders. Regression trees use variance instead of Gini.

Only the order of the values matters, so scaling or taking logs of a feature changes nothing. Trees also find interactions without help: a split on age *below* a split on country applies to that country only.

Left alone, a tree grows until every leaf is pure and has memorized the noise. Limit the depth or the rows per leaf, or average many trees.
