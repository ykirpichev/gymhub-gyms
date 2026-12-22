Expanding the search through border points is the usual mistake. It merges two clusters that only share a border point, which the second case checks.

This version compares every pair, 25 million distances for 5,000 points, a row at a time in NumPy. For millions of points, put them in a grid with cells of side `eps`; each point's neighbours are then in the 3 × 3 cells around it.

Scale matters as much as in k-means. For latitude and longitude, project to metres first: a degree of longitude is much shorter in Oslo than in Nairobi.
