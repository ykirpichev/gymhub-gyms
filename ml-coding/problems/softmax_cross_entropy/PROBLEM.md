# Stable softmax and cross-entropy

Compute class probabilities and mean cross-entropy from logits. Even when the probability of the correct class rounds to zero, the loss must remain finite.

Write `solve(logits, labels)` for a batch of `N` examples and `C` classes.

- `logits`: an `N × C` list of lists (or array) of floats. `N ≥ 1`, `C ≥ 1`.
- `labels`: `N` integer class indices.

Return a tuple `(probs, loss)`:

- `probs`: an `N × C` NumPy array; row `i` is `softmax(logits[i])`.
- `loss`: a Python float, the **mean** cross-entropy `-(1/N) Σᵢ log probs[i, labels[i]]`.

If any label is outside `[0, C)`, raise `ValueError`.

Logits can be as large as `1e4` or as small as `-1e4`. `exp` of such values overflows or underflows in float64, so a direct implementation returns `nan` or `inf`. Your results must stay finite and accurate.

```
solve([[1.0, 2.0, 3.0]], [2])
-> (array([[0.0900, 0.2447, 0.6652]]), 0.4076)
```

The LLM gym's [`cross_entropy`](#/gym/llm/cross_entropy) adds padding targets and label smoothing on a GPU.

**Follow-ups** (answered in the worked solution)

- Derive the gradient with respect to the logits.
- Add label smoothing. What does it change in the loss and the gradient?
- How would you compute this for a vocabulary of 150K without storing all probabilities?
