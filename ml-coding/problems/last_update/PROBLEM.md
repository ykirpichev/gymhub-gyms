# The dashboard is one update behind

A training loop logs the weight before every update. A teammate uses the final log entry to reconstruct the exported model.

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
