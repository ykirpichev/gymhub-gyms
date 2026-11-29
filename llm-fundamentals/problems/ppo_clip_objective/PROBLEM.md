# The PPO clipped objective

Compute the PPO clipped surrogate (to be maximized) over a batch of tokens. `ratio[i]` is
`π_new(a_i) / π_old(a_i)`, `adv[i]` the advantage, and `eps` the clip range. Return the mean over tokens of
`min(ratio · adv, clip(ratio, 1 − eps, 1 + eps) · adv)`.
