#### A solution
```python
def solve(seqs: list[list[int]], pad: int) -> list[list[list[int]] | list[int]]:
    max_len = max((len(s) for s in seqs), default=0)
    batch = [list(s) + [pad] * (max_len - len(s)) for s in seqs]
    lengths = [len(s) for s in seqs]
    mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seqs]
    return [batch, lengths, mask]
```

In a real `collate_fn` you would return tensors: `torch.tensor(batch)`, and the mask as `bool`. The pad id must
be a token the model can embed (often a dedicated `<pad>` id), and the loss must skip it, usually with
`ignore_index` in `cross_entropy`.

#### Pitfalls
- `max(...)` of an empty list raises: use `default=0`.
- Padding the mask with the pad value instead of 0.
