#### Approach

Placement and layout are separate jobs. First-fit only needs the free space per row. Once every row's pieces are known, one slice per piece fills four arrays.

`segments` is the source of truth. The mask follows from it: equal non-zero segment, and key not after query. Padding is segment 0, so `pad_id` can also be a real token without confusion.

#### A solution

```python
import numpy as np
from numpy.typing import NDArray


Ints = NDArray[np.int64]


def solve(docs: list[list[int]], seq_len: int, pad_id: int) -> tuple[Ints, Ints, Ints, Ints, NDArray[np.bool_]]:
    rows: list[list[list[int]]] = []
    room: list[int] = []
    for doc in docs:
        for start in range(0, len(doc), seq_len):
            piece = doc[start : start + seq_len]
            r = next((i for i, free in enumerate(room) if free >= len(piece)), len(rows))
            if r == len(rows):
                rows.append([])
                room.append(seq_len)
            rows[r].append(piece)
            room[r] -= len(piece)

    shape = (len(rows), seq_len)
    tokens = np.full(shape, pad_id, dtype=np.int64)
    labels = np.full(shape, -100, dtype=np.int64)
    positions = np.zeros(shape, dtype=np.int64)
    segments = np.zeros(shape, dtype=np.int64)
    for r, pieces in enumerate(rows):
        at = 0
        for number, piece in enumerate(pieces, start=1):
            here = np.s_[r, at : at + len(piece)]
            tokens[here] = piece
            labels[here] = piece[1:] + [-100]
            positions[here] = np.arange(len(piece))
            segments[here] = number
            at += len(piece)

    query, key = segments[:, :, None], segments[:, None, :]
    mask = (query == key) & (query > 0) & np.tri(seq_len, dtype=bool)
    return tokens, labels, positions, segments, mask
```

#### What it costs

First-fit scans up to `R` rows per piece, `O(pieces · R)`. Real loaders keep a small window of open rows instead. The mask takes `R · L²` booleans, which is 1 GB for 256 rows of 2,048 tokens.

#### Pitfalls

- Shifting the whole row to make the labels. The last token of one document is then trained to predict the first token of the next.
- Deriving the padding mask from `tokens != pad_id`.
- Leaving positions running across the row, so the same document gets different embeddings depending on where it landed.
- Merging two pieces of one document that land in the same row into one segment. They are separate pieces here.

#### Follow-up answers

- **No block mask.** Tokens attend to unrelated earlier documents. The model learns to ignore them, spends capacity on it, and never sees a clean start of context. Many large runs accept this for short documents, but evaluation prompts then differ from training.
- **Flash attention.** It takes the lengths of the segments and runs a separate causal attention on each stretch of the concatenated tokens. No mask exists, and cost falls from `L²` to the sum of squared segment lengths.
- **Cut documents.** The target is known and correct, so training on it is fine if you keep one extra token when cutting. Many loaders use pieces that overlap by one token for this reason.
