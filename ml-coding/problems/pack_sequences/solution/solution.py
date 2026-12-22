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
