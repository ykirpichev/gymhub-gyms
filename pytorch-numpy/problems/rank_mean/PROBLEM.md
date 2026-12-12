# The last batch lies

The final evaluation batches are uneven. Each pair contains a local **sum** of losses and the number of examples on that rank.

```python
ranks = [(12, 4), (8, 1)]
total = sum(loss for loss, count in ranks)
samples = sum(count for loss, count in ranks)
print(total / samples)
```

**What is the global mean loss per example?**
