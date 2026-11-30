## Hint 1

`itertools.combinations(others, size)` lists the subsets of each size; build the key with
`",".join(map(str, sorted(S)))`.

## Hint 2

Check: the values must sum to `v[all] − v[""]`.
