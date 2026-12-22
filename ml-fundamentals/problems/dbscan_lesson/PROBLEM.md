# Density instead of centers

```python
points = [1.0, 1.2, 1.4, 1.9, 5.0, 8.0, 8.1, 8.3]
EPS, MIN_POINTS = 0.5, 3

near = [[j for j, q in enumerate(points) if abs(p - q) <= EPS] for p in points]
core = [len(n) >= MIN_POINTS for n in near]            # a point counts itself
for p, n, c in zip(points, near, core):
    kind = "core" if c else "border" if any(core[j] for j in n) else "noise"
    print(p, len(n), kind)
```

The program prints:

```text
1.0 3 core
1.2 3 core
1.4 4 core
1.9 2 border
5.0 1 noise
8.0 3 core
8.1 3 core
8.3 3 core
```

A **core** point has at least `min_points` neighbours within `eps`, itself included. Core points within `eps` of each other belong to the same cluster, and chains of them can follow any shape. A non-core point near a core point is a **border** point: it joins the cluster but doesn't extend it. Everything else is **noise**.

You don't choose the number of clusters, but `eps` decides everything. Plot each point's distance to its k-th neighbour in sorted order and look for the bend. One `eps` can't serve clusters of very different density; HDBSCAN handles those.
