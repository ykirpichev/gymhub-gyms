# Can batching reverse an update?

The model thinks 70% of tokens belong to class 1. We have 15 positive tokens out of 20. A training step ought to raise the prediction. Why does it fall when we split the same data into three batches?

### The five sequences

Take the data from [Batches by token budget](#/gym/pytorch-numpy/token_budget_batches). Each sequence repeats one target on all its valid tokens. The budget is 12 padded slots per batch. Sort by length and group the sequences just as in that exercise.

| Sequence | Length | Label |
|---|---|---|
| 0 | 5 | 0 |
| 1 | 2 | 1 |
| 2 | 8 | 1 |
| 3 | 3 | 1 |
| 4 | 2 | 1 |

The classifier predicts logits `[0, b]` at every position. Prepare the three batches in CPU PyTorch.

```python
import math
import torch

lengths = [5, 2, 8, 3, 2]
labels = [0, 1, 1, 1, 1]
groups = [[1, 4, 3], [0], [2]]

def pad(group):
    rows = [torch.full((lengths[i],), labels[i], dtype=torch.long) for i in group]
    return torch.nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=-100)

batches = [pad(group) for group in groups]
assert [int(y.ne(-100).sum()) for y in batches] == [7, 5, 8]
b = torch.tensor(math.log(7 / 3), dtype=torch.float64, requires_grad=True)
assert math.isclose(b.sigmoid().item(), 0.7)
print("Valid tokens per group", [int(y.ne(-100).sum()) for y in batches])
```

### Predict before training

The derivative of binary cross-entropy with respect to this bias is `sigmoid(b) − label` for each real token. Each of the three groups contains just one class. Write down the three derivatives. Which group gains influence if each group gets an equal vote?

1. [Select the correct token scores](#/gym/pytorch-numpy/torch_pick) and [repair the masked loss](#/gym/pytorch-numpy/token_loss) if you skipped those earlier exercises.
2. [Fix the training update](#/gym/pytorch-numpy/token_update) so the grouping cannot change the result.
3. [Restart from a checkpoint](#/gym/pytorch-numpy/token_resume) and check the next update.
4. [Compare two ways to select scores](#/gym/pytorch-numpy/token_benchmark) in the optional timing lab.
