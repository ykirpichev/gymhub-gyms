# The mix changed, the classes did not

```python
def at_new_rate(p, old_rate, new_rate):
    """The probability of class 1 when its base rate moves from old_rate to new_rate."""
    yes = p * new_rate / old_rate
    no = (1 - p) * (1 - new_rate) / (1 - old_rate)
    return yes / (yes + no)


for p in (0.2, 0.5, 0.9):                              # trained on a balanced sample, 0.5% fraud in production
    print(p, "->", round(at_new_rate(p, 0.5, 0.005), 4))
```

The program prints:

```text
0.2 -> 0.0013
0.5 -> 0.005
0.9 -> 0.0433
```

| Shift | What changes | Example | What to do |
|---|---|---|---|
| covariate shift | `p(x)` | a new camera in every clinic | reweight training rows, or collect new ones |
| label shift | `p(y)` | flu season, a fraud wave | correct the probabilities, move the threshold |
| concept drift | `p(y given x)` | "sick" starts to mean "great" | new labels; nothing else helps |

Under **label shift** each class still looks the same; there is only more or less of it. Bayes' rule says the odds scale with the ratio of the base rates, which is what the function does. The same correction undoes class rebalancing: a model trained on 50% fraud overstates every probability.

Often the new rate is unknown. You can estimate it from unlabelled data. Guess a rate, correct the probabilities, take their average as the new guess, and repeat. This is an EM algorithm, and it converges to the maximum-likelihood class mix.
