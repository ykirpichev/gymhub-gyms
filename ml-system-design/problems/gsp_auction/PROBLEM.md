# Run a second-price ad auction

Write `solve(bids, pctrs, n_slots, reserve)` for a generalised second-price auction.

- `bids[i]`: ad `i`'s bid per click; `pctrs[i]`: its predicted click-through rate (> 0).
- An ad is **eligible** only if its bid is at least `reserve` (the minimum price per click).
- Rank eligible ads by `bid × pctr`, highest first (ties: lower index first). The top `n_slots` win, slot by slot.
- The winner in slot `s` pays per click `max(reserve, bid' × pctr' / pctr_s)`, where `'` is the eligible ad ranked
  just below it (whether or not that ad won a slot). If no eligible ad is ranked below, it pays `reserve`.

Return a list of `[ad_index, price]` for the winners, top slot first.

```
solve([2.0, 3.0, 1.0], [0.05, 0.02, 0.06], 2, 0.1) -> [[0, 1.2], [1, 3.0]]
```

eCPMs per click-weighted impression: ad 0 = 0.10, ad 2 = 0.06, ad 1 = 0.06 (tie, ad 1 has the lower index so it
ranks second). Ad 0 pays `0.06 / 0.05 = 1.2`; ad 1 pays `0.06 / 0.02 = 3.0`, its full bid, because the ad below it
is exactly as good.

#### Follow-ups

- Why does the price divide by the winner's own pCTR, and what happens to prices if the model over-predicts CTR for
  one advertiser?
- GSP is not truthful. What is, and why do platforms still use GSP or first-price auctions?
