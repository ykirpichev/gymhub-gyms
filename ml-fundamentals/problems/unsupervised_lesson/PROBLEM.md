# k-means, and when it is the wrong tool

```python
import numpy as np

rng = np.random.default_rng(0)
group = np.repeat([0, 1], 100)                         # two kinds of customers
visits = rng.normal(np.where(group == 0, 2, 9), 1)
spend = rng.normal(5000, 1500, 200)                    # unrelated to the group
X = np.column_stack([visits, spend])


def kmeans(X, k=2, steps=50):
    centers = X[[0, -1]]
    for _ in range(steps):
        nearest = ((X[:, None] - centers) ** 2).sum(axis=2).argmin(axis=1)
        centers = np.array([X[nearest == c].mean(axis=0) for c in range(k)])
    return nearest


for name, data in (("raw", X), ("standardized", (X - X.mean(axis=0)) / X.std(axis=0))):
    match = np.mean(kmeans(data) == group)
    print(name, max(match, 1 - match))
```

The program prints:

```text
raw 0.555
standardized 1.0
```

k-means alternates two steps: assign each point to the nearest center, move each center to the mean of its points. Dollars have a far larger variance than visits, so on raw data only the dollars count.

| Method | A cluster is | Choose it when |
|---|---|---|
| k-means | the points nearest a center | clusters are round and of similar size, and you know `k` |
| Gaussian mixture | an ellipse with a weight | clusters overlap or stretch, and you want probabilities |
| hierarchical | a branch of a merge tree | the data is small and you want to pick the level later |
| DBSCAN | a dense region | shapes are odd and there is noise |

**PCA** projects centered data onto the directions of largest variance. It never sees labels, so the direction that separates your classes may be one it drops. **t-SNE** and **UMAP** draw neighbourhoods; distances between their islands and the sizes of the islands mean little.

Don't confuse k-means with **k nearest neighbours**. That is a supervised method, and its `k` is the number of labelled rows that vote.
