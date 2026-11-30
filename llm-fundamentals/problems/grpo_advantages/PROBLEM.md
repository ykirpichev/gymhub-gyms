# Group-relative advantages

Compute GRPO advantages. `rewards` holds one list per prompt: the rewards of that prompt's group of sampled responses.
For each group, the advantage of response `i` is `(r_i − mean) / (std + 1e-6)` with the population standard deviation.
Return the advantages with the same nesting.
