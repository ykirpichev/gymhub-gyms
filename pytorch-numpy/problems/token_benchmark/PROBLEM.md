# One-hot or gather?

**Optional CPU lab.** The token classifier needs one score per token. A teammate multiplies the score table by a one-hot mask. Does it help when the vocabulary grows?

Start with the 20 valid targets from the [five sequences](#/gym/pytorch-numpy/token_project). Replicate them for timing. The first attempt below reduces the wrong axis. Predict the output length and repair the line before comparing times.

```python
import torch

scores = torch.arange(6.).reshape(2, 3)
ids = torch.tensor([[2], [0]])
mask = torch.zeros_like(scores).scatter_(1, ids, 1.)
wrong = (mask * scores).sum(0)
assert wrong.shape != (len(scores),)
print("Unexpected shape", wrong.shape)
```

### Run a fair comparison

Use the same scores for both methods. The dense method reuses its mask for the product. Both methods return a vector, so we exclude that common output and the shared inputs when counting temporary storage. The count covers explicit tensors allocated in the function. Framework workspaces and allocator caching can change process memory.

```python
from statistics import median
from timeit import repeat
import torch

def dense(x, ids):
    mask = torch.zeros_like(x).scatter_(1, ids, 1.)
    return mask.mul_(x).sum(1)

def select(x, ids):
    return x.gather(1, ids).squeeze(1)

def trial(classes):
    ids = torch.tensor([0] * 5 + [1] * 15).repeat(32)[:, None]
    x = torch.randn(len(ids), classes, generator=torch.Generator().manual_seed(5))
    torch.testing.assert_close(dense(x, ids), select(x, ids))
    for method in (dense, select):
        for _ in range(3):
            method(x, ids)
        samples = repeat(lambda: method(x, ids), number=5, repeat=5)
        peak_bytes = x.numel() * x.element_size() if method is dense else 0
        print(classes, method.__name__, round(median(samples) * 1000 / 5, 4),
              "ms per call,", peak_bytes, "explicit temporary bytes")

print("CPU threads", torch.get_num_threads())
for classes in (2, 1024):
    trial(classes)
```

With 640 rows, 1,024 classes and float32 scores, the dense mask needs 2,621,440 bytes. Gather writes only the selected column and squeezing is a view. Record both medians, the class count and your CPU thread count. Try doubling the vocabulary. Which method touches every score? Check numerical equality first and interpret timings on your own hardware. There is no speed threshold.
