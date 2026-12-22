# Calibration when one number is not enough

```python
rates = [(0.10, 100), (0.30, 50), (0.20, 50), (0.60, 40)]   # (observed rate, rows), by rising score

blocks = []
for rate, rows in rates:
    blocks.append([rate, rows])
    while len(blocks) > 1 and blocks[-2][0] >= blocks[-1][0]:
        r2, n2 = blocks.pop()
        r1, n1 = blocks.pop()
        blocks.append([(r1 * n1 + r2 * n2) / (n1 + n2), n1 + n2])

print([(round(r, 2), n) for r, n in blocks])
```

The program prints `[(0.1, 100), (0.25, 100), (0.6, 40)]`.

Scores from boosted trees or SVMs can be wrong in ways one temperature can't fix: too low in the middle and too high at the top. All you want to keep is the order: a higher score must not get a lower probability.

**Isotonic regression** finds the closest non-decreasing curve in squared error. Go through the rates in score order, and whenever one falls below its predecessor, **pool** the two into their weighted average and look back again. The method is called pool adjacent violators (PAV).

It has many degrees of freedom, so it needs a few thousand validation rows. With fewer, use Platt scaling, a logistic regression on the score with two parameters. Isotonic output has flat steps, which create ties where the ranking used to be strict.
