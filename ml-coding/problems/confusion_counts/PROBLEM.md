# Where did the returns go?

An online store routes messages to billing (0), returns (1) or delivery (2). The dashboard shows only one misrouted return even though the logs contain two.

Write `solve(actual, predicted, classes)`. Return a `classes × classes` NumPy array of int64 counts. Row `i` is the true class, column `j` the predicted class. Both input lists have the same length, possibly zero. Class IDs lie in `[0, classes)` and `classes >= 1`.

```
solve([1, 1, 1, 0], [2, 2, 1, 0], 3)
→ [[1, 0, 0],
   [0, 1, 2],
   [0, 0, 0]]
```

Use a vectorized reduction. Avoid a Python loop over the messages and avoid a one-hot matrix per example.

#### Interview follow-up

How could you verify the total number of messages and the number routed correctly without inspecting every cell?
