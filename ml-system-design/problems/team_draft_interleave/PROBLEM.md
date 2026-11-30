# Team-draft interleaving

Write `solve(ranking_a, ranking_b, coins, k, clicks)`.

Build a merged list of at most `k` results by **team draft**:

- Repeat while the list is shorter than `k`. Let `nA`, `nB` be how many results each team has placed.
- If `nA < nB`, A picks. If `nB < nA`, B picks. If they are equal, take the next value from `coins` (a list of
  booleans, used in order and only on ties): `True` means A picks, `False` means B picks.
- The picking team places its highest-ranked result that is not yet in the merged list, and it is credited to that
  team. If the picking team has none left, the other team picks instead; if neither has any, stop.

Then count clicks: each id in `clicks` that is in the merged list scores one point for the team that placed it.
Return `[merged, winner]` with `winner` `"A"`, `"B"` or `"tie"`.

```
solve(["d1", "d2", "d3"], ["d2", "d4", "d1"], [True, False], 4, ["d4"])
-> [["d1", "d2", "d4", "d3"], "B"]
```

A wins the first coin and places `d1`; B places `d2`. Tie again, B wins the coin and places `d4`; then A, with fewer
picks, places `d3`. The click on `d4` goes to B.

#### Follow-ups

- Why does the coin matter? What bias appears if A always picks first?
- How many impressions does interleaving need compared with an A/B test, and what can it not tell you?
