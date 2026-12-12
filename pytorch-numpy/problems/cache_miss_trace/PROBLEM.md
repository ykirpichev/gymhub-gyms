# Can the old batch still run?

Use this miniature cache with exact length guards and room for two graphs. A miss when full runs eagerly. Entries never expire.

```python
cache: set[int] = set()
eager = 0
for length in [8, 16, 8, 24, 16, 24]:
    if length in cache:
        continue
    if len(cache) < 2:
        cache.add(length)
    else:
        eager += 1
print(eager)
```

**How many calls run eagerly in this simulation?**
