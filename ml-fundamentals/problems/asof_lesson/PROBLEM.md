# What did we know at that moment?

```python
from bisect import bisect_right
from itertools import accumulate

payment_times = [10, 20, 35, 60]                       # sorted
amounts = [5, 7, 1, 9]
total = [0, *accumulate(amounts)]                      # total[k] = sum of the first k


def spent_by(t):
    return total[bisect_right(payment_times, t)]       # payments at time <= t


print([spent_by(t) for t in (5, 20, 59, 100)])
```

The program prints `[0, 12, 13, 22]`.

To train a model that decides at time `t`, each training row needs the features **as they were at `t`**. Joining today's customer table to last year's labels gives the model totals that include the fraud it should predict.

Event time isn't enough either. If payments reach the feature store an hour late, a decision at 12:00 can't see a payment made at 11:30, even though its timestamp says 11:30. Training on it creates training-serving skew: the offline score is better than anything production can reach.

Sort each customer's events once. Then a count or a sum over a time window is the difference of two prefix sums, found with two binary searches.
