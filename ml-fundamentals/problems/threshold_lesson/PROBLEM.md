# From a score to an action

```python
import numpy as np

score = np.array([0.9, 0.8, 0.8, 0.6, 0.3, 0.1])
fraud = np.array([1, 0, 1, 1, 0, 0])
MISS, REVIEW = 100, 30                                 # dollars

order = np.argsort(-score, kind="stable")
caught = np.cumsum(fraud[order])
flagged = np.arange(1, 7)
cost = (fraud.sum() - caught) * MISS + flagged * REVIEW

s = score[order]
allowed = np.append(s[:-1] != s[1:], True)             # equal scores are flagged together
for t, c, ok in zip(s, cost, allowed):
    print(t, c, "" if ok else "not a threshold")
```

The program prints:

```text
0.9 230 
0.8 260 not a threshold
0.8 190 
0.6 120 
0.3 150 
0.1 180
```

A score isn't a decision. The decision needs the price of each mistake, and 0.5 is almost never the right cutoff.

Sort by score once; then every threshold is a prefix of the sorted list, and running sums give its cost. The only trap is **ties**: a rule "flag if score ≥ t" can't separate two rows with the same score, so only the last row of each tied block is a real option. Flagging nothing is an option too.

If the scores are true probabilities you don't need the sweep. Acting is worth it when the expected loss of doing nothing is larger, which gives a threshold from the costs alone. Try to derive it in the next question.
