# In-batch softmax with the logQ correction

Write `solve(user_emb, item_emb, item_prob, temperature)` that returns the training loss of a two-tower retriever on
one batch.

- `user_emb`: `B` user embeddings (a list of `B` lists of `d` floats). Row `i` is the user of the `i`-th pair.
- `item_emb`: the `B` positive items, row `i` engaged with by user `i`.
- `item_prob`: `B` floats, the probability that item `i` appears in a batch (its sampling frequency).
- `temperature`: a positive float.

Score every user against every item in the batch, subtract the log sampling probability of the column's item, and
take the softmax cross-entropy with the diagonal as the label:

```
logits[i][j] = dot(user_emb[i], item_emb[j]) / temperature - ln(item_prob[j])
loss = mean over i of ( logsumexp(logits[i]) - logits[i][i] )
```

Return the loss as a float. Use a numerically stable log-sum-exp.

#### What interviewers look for

- Knowing why the correction exists: popular items are sampled as negatives more often.
- A stable log-sum-exp, applied row by row.
- Knowing what the temperature does to hard negatives.

#### Follow-ups

- How do you estimate `item_prob` in a streaming setting where the catalogue changes every hour?
- The same item appears twice in a batch for two different users. What goes wrong, and how do you fix it?
- How would you add a few uniformly sampled negatives to this loss?
