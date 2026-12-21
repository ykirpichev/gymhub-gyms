# Compare pre-update and post-update weights

Compare the weight logged before the last gradient update with the weight exported after that update.

```python
weight = 0.0
history: list[float] = []
for _ in range(3):
    history.append(weight)
    weight -= 0.5 * (weight - 8)
print(weight - history[-1])
```

How far above the last logged value is the exported weight?

Predict the number before running the snippet.
