# Find delivery hotspots

Cluster delivery stops on a map with DBSCAN. `points` holds `[x, y]` pairs. Two points are neighbours if their Euclidean distance is at most `eps`; a point is its own neighbour.

- A point with at least `min_points` neighbours is a core point. Core points that are neighbours share a cluster.
- Number the clusters 0, 1, 2, … by the smallest index of their core points.
- A non-core point with a core neighbour gets the **smallest** cluster number among its core neighbours. Every other point gets `-1`.

Return the list of labels. There can be 5,000 points, some of them exactly `eps` apart; coordinates are integers.
