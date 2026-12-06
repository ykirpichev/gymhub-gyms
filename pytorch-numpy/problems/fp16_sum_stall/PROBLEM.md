# Where an FP16 sum stops

```python
s = np.float16(0)
for _ in range(10000):
    s = np.float16(s + np.float16(0.01))
```

The exact answer would be about 100. What value does `s` hold at the end?
