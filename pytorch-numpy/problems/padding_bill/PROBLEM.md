# Paying for empty seats

A translator pads every sentence to the length of the longest one in its batch. The two batches below are processed separately.

```python
batches = [[2, 9], [3, 8]]
slots = sum(len(b) * max(b) for b in batches)
tokens = sum(map(sum, batches))
print(slots - tokens)
```

**How many padding tokens are processed?**
