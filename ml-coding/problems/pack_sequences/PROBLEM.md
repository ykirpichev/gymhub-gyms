# Pack documents into training rows

Padding every document to the context length wastes most of a pretraining batch. Pack several documents into each row instead, without letting any token see or predict another document.

Write `solve(docs, seq_len, pad_id)`. `docs` is a list of token-id lists, possibly empty lists. Return `(tokens, labels, positions, segments, mask)`.

**Placement.** Cut each document into pieces of at most `seq_len` tokens, in order. Skip empty documents. Take the pieces in order and put each one, unbroken, in the **first** row that still has room for all of it, directly after what the row holds. Open a new row at the end when none has room.

**Arrays.** With `R` rows and `L = seq_len`:

- `tokens`: `R × L` ints, `pad_id` in unused places.
- `labels`: `R × L` ints, the token each position should predict: the next token of the same piece, or `-100` at the last token of a piece and on padding.
- `positions`: `R × L` ints, the index within the piece, restarting at 0 for each. Padding gets 0.
- `segments`: `R × L` ints, `1, 2, …` for the pieces of a row from left to right and 0 for padding.
- `mask`: `R × L × L` booleans. `mask[r, i, j]` is true when position `i` may attend to position `j`: both are in the same piece and `j <= i`. Padding attends to nothing and nothing attends to it.

With no pieces, `R = 0` and the arrays have shapes `(0, L)` and `(0, L, L)`.

```
solve([[5, 6, 7], [8, 9], [3]], 4, 0)
-> tokens    [[5, 6, 7, 3],        [8, 9, 0, 0]]
   labels    [[6, 7, -100, -100],  [9, -100, -100, -100]]
   positions [[0, 1, 2, 0],        [0, 1, 0, 0]]
   segments  [[1, 1, 1, 2],        [1, 1, 0, 0]]
```

A document may contain `pad_id` as a real token.

**Follow-ups** (answered in the worked solution)

- What does a model learn if you skip the block mask and only restart the positions?
- How does flash attention handle this without an `L × L` mask?
- Should the last token of a cut piece predict the first token of the next piece?
