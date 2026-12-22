# Test a click-through rate properly

Analyse an A/B test on click-through rate. Users were randomized; the log has one row per user and day.

`rows` holds `[user, arm, clicks, views]` with arm `"A"` or `"B"`. A user is always in one arm and can have many rows, including rows without views.

1. Add up clicks and views per user. Ignore users without any views.
2. For each arm with `n` users: `R = total clicks / total views`, `e = (clicks − R·views) / (mean views per user)` for each user, and `variance = Σe² / (n − 1) / n`.
3. `diff = R_B − R_A`, `se = sqrt(variance_A + variance_B)`, `z = diff / se`.

Return `[R_A, R_B, diff, se, z]`. Each arm has at least two users with views, and `se > 0`.
