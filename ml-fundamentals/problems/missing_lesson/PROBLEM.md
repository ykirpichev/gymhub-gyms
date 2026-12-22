# Missing values pick a side

```python
rows = [(1.0, 0), (2.0, 0), (8.0, 1), (9.0, 1), (None, 1), (None, 1)]   # (income, defaulted)


def errors(side):
    return min(side.count(0), side.count(1))           # the majority label is the prediction


for missing_left in (True, False):
    left = [y for v, y in rows if (missing_left if v is None else v < 5)]
    right = [y for v, y in rows if not (missing_left if v is None else v < 5)]
    print("missing left" if missing_left else "missing right", errors(left) + errors(right))
```

The program prints:

```text
missing left 2
missing right 0
```

People who don't state their income may default more often. Replacing the gap with the mean throws that signal away. With a linear model, add an `is_missing` column next to the imputed value. A boosted tree does it by itself: each split tries the missing rows on both sides and stores the better one as its **default direction**.

At prediction time a value may be missing in a feature that was always present in training. The direction then never had evidence behind it, so monitor the missing rate of every feature.
