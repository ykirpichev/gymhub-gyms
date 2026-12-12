# A padded token can still listen

A sequence has two real tokens and one padding token. The mask below filters keys but forgets to filter queries.

```python
import numpy as np

valid = np.array([True, True, False])
causal = np.tril(np.ones((3, 3), dtype=bool))
allowed = causal & valid[None, :]
print(allowed[-1].sum())
```

How many keys can the padded final query still attend to?

Predict the number before running the snippet.
