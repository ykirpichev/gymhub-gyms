# Pick token scores in PyTorch

**Token classifier, part 1.** A model assigns one score to each class. Its input pipeline replaces missing labels with `-100`. The starter loses the batch dimension on a single row and fails on padding.

Repair `solve(logits, targets)`. The grader supplies floating logits of shape `(N, C)` and int64 labels of shape `(N,)`. Return a vector of log probabilities for the target classes. Use zero for ignored rows. Keep the dtype and device of the logits. Use stable log probabilities even for scores near 1,000.

```python
import torch

x = torch.tensor([[2., 0.], [0., 0.]])
y = torch.tensor([0, -100])
# solve(x, y) should be approximately tensor([-0.1269, 0.])
```

Once this works, [reduce a padded batch](#/gym/pytorch-numpy/token_loss).
