# Pad a batch of sequences

Token zero can be a real word **and** the padding value. Your collator must preserve the distinction so the model can attend to every real word.

Write `solve(seqs, pad)` for a list of integer sequences (token ids) of different lengths. Return `[batch, lengths, mask]`:

- `batch`: each sequence right-padded with `pad` to the length of the longest one,
- `lengths`: the original lengths,
- `mask`: 1 for real tokens and 0 for padding, the same shape as `batch`.

All three are lists (of lists). An empty batch returns `[[], [], []]`; an empty sequence is a row of padding.

```
solve([[5, 6, 7], [8]], 0)  ->  [[[5, 6, 7], [8, 0, 0]], [3, 1], [[1, 1, 1], [1, 0, 0]]]
```

#### What interviewers look for

- Getting the shapes right first: `B × max_len` for both the batch and the mask.
- Knowing where the mask goes: added as `-inf` to attention scores at padded keys, and used to ignore padded positions in the loss.

#### Follow-ups

- Left padding or right padding for batched generation with a decoder-only model, and why?
- How does `torch.nn.utils.rnn.pad_sequence` relate to this?
- How much of this batch is padding, and how would bucketing reduce it?
