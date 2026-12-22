## Hint 1

Subtract each row's maximum before `exp`: logits of ±1000 overflow otherwise.

## Hint 2

`logp[np.arange(N), labels]` picks the log-probability of the right class in every row.
