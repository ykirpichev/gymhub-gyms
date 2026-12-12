# A low-rank adapter on a tight budget

You freeze a dense projection and train only two low-rank matrices. The training budget counts scalar parameters.

```python
in_features, out_features, rank = 12, 8, 2
down = (rank, in_features)
up = (out_features, rank)
print(down[0] * down[1] + up[0] * up[1])
```

How many scalar parameters receive updates? Exclude biases.

Predict the number before running the snippet.
