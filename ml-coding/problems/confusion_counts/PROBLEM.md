# Count repeated predictions in a confusion matrix

Build a confusion matrix. If the true class is 1 and the predicted class is 2 for two different examples, both must contribute to cell `[1, 2]`.

Write `solve(actual, predicted, classes)`. Return a `classes × classes` NumPy array of int64 counts. Row `i` is the true class, column `j` the predicted class. Both input lists have the same length, possibly zero. Class IDs lie in `[0, classes)` and `classes >= 1`.

```
solve([1, 1, 1, 0], [2, 2, 1, 0], 3)
→ [[1, 0, 0],
   [0, 1, 2],
   [0, 0, 0]]
```

Use a vectorized reduction. Avoid a Python loop over the examples and avoid a one-hot matrix per example.

**Follow-up** (answered in the worked solution)

- How could you verify the total number of examples and the number classified correctly without inspecting every cell?
