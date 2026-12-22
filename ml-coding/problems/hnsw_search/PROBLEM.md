# Search an HNSW graph

Most vector databases answer queries by walking a graph. Nearby items are linked, and a few sparse layers on top give the walk a good starting point. Write the query side.

`solve(dist, layers, entry, deleted, ef, k)` returns up to `k` item ids, closest first.

- `dist(i)`: the distance from the query to item `i`. This is the expensive part: **call it at most once per item** in a query.
- `layers`: adjacency dicts from item id to a list of neighbour ids, from the top layer to the bottom one. Every item of a layer also exists in the layers below it.
- `entry`: an item of the top layer.
- `deleted`: a set of ids. Deleted items still have links and must be walked through, but never returned.
- `ef >= k >= 1`.

Wherever items are compared, order them by distance, then by id.

**Upper layers** (all but the last). From the current item, compute the distances of all its neighbours and move to the closest one if it beats the current item. Repeat until it does not. The last item is the starting point in the next layer. With one layer, start at `entry`.

**Bottom layer.** Keep a set of items to expand, and the best `ef` items found so far that are not deleted. Both begin with the starting point.

1. Take the closest item that has not been expanded. If `ef` results are held and this item comes after the worst of them, stop. Stop also when nothing is left.
2. For each neighbour not met before in this layer, compute its distance. If fewer than `ef` results are held, or it beats the worst one, add it to the items to expand and, unless it is deleted, to the results. Keep only the best `ef` results.

Return the best `k` results.

```
positions on a line: 0:0.0  1:1.0  2:2.0  3:3.0  4:4.0,  query at 3.2
layers = [{0: [4], 4: [0]}, {0: [1], 1: [0, 2], 2: [1, 3], 3: [2, 4], 4: [3]}]
solve(dist, layers, 0, {3}, 2, 2)
-> [4, 2]
```

Item 3 is the closest but deleted. The walk goes through it from 4 to reach 2.

The grader counts the calls of `dist`. One test has 5,000 items, where a scan would need 5,000 calls and the walk needs a few hundred.

**Follow-ups** (answered in the worked solution)

- 30% of the items are deleted. What happens to speed and recall?
- A query has a filter that 1% of items pass. Does the same trick work?
