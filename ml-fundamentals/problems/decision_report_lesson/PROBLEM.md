# From raw scores to a recommendation

```python
import numpy as np

rng = np.random.default_rng(0)
cost = np.array([0.0, 5.0, 0.0, 100.0, 5.0])           # dollars lost on five test rows
baseline = np.array([0.0, 0.0, 0.0, 100.0, 100.0])     # the same rows if we do nothing

saved = baseline - cost
draws = rng.integers(0, 5, (1000, 5))
low, high = np.percentile(saved[draws].mean(axis=1), [2.5, 97.5])
print(f"saves {saved.mean():.0f} per row, 95% interval {low:.0f} to {high:.0f}")
```

The program prints `saves 18 per row, 95% interval -3 to 57`.

A model with a good AUC isn't a recommendation. A decision maker needs what you would do, what it saves compared with today, and how sure you are.

| Step | Rows | Why |
|---|---|---|
| train the model | training | |
| calibrate the scores | validation | the training scores are overconfident |
| set the threshold from the costs | none | `p* = C_fp / (C_fp + C_fn)` needs only true probabilities |
| compute the saving and its interval | test | nothing was chosen on these rows |

**Platt scaling** fits `p = sigmoid(a · score + b)` on validation rows: a logistic regression with one feature. The intercept corrects the base rate, which temperature scaling can't.

Compare with the best *constant* policy, "flag everything" or "flag nothing". When positives are very rare or mistakes are cheap, doing nothing is hard to beat, and it's better to find that out before launch. An interval that contains 0, as in this example with five rows, means you don't know yet.
