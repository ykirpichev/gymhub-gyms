"""Grader for pack_sequences. Private: learners see PROBLEM.md, HINTS.md and the starter only."""

import numpy as np

from gymkit.spec import Problem


def reference(docs, seq_len, pad_id):
    rows = []
    for doc in docs:
        while doc:
            piece, doc = doc[:seq_len], doc[seq_len:]
            for row in rows:
                if sum(map(len, row)) + len(piece) <= seq_len:
                    row.append(piece)
                    break
            else:
                rows.append([piece])
    shape = (len(rows), seq_len)
    tokens, labels = np.full(shape, pad_id, np.int64), np.full(shape, -100, np.int64)
    positions, segments = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
    mask = np.zeros((*shape, seq_len), bool)
    for r, row in enumerate(rows):
        spots = [(s, k, piece) for s, piece in enumerate(row, 1) for k in range(len(piece))]
        for i, (s, k, piece) in enumerate(spots):
            tokens[r, i], positions[r, i], segments[r, i] = piece[k], k, s
            if k + 1 < len(piece):
                labels[r, i] = piece[k + 1]
            mask[r, i, i - k:i + 1] = True
    return tokens, labels, positions, segments, mask


def compare(got, want, case):
    if not isinstance(got, (tuple, list)) or len(got) != 5:
        raise AssertionError("return (tokens, labels, positions, segments, mask)")
    for name, a, b in zip(("tokens", "labels", "positions", "segments", "mask"), got, want):
        a = np.asarray(a)
        if a.shape != b.shape:
            raise AssertionError(f"{name}: shape {a.shape}, expected {b.shape}")
        if name == "mask" and a.dtype != bool:
            raise AssertionError(f"mask: dtype {a.dtype}, expected bool")
        if (a != b).any():
            at = tuple(int(v) for v in np.argwhere(a != b)[0])
            raise AssertionError(f"{name}{list(at)}: got {a[at]}, expected {b[at]}")


def functional_cases():
    rng = np.random.default_rng(1)
    many = [rng.integers(0, 50, int(n)).tolist() for n in rng.integers(0, 40, 60)]
    cases = [
        ("example", [[5, 6, 7], [8, 9], [3]], 4, 0),
        ("no documents", [], 5, 0),
        ("only empty documents", [[], []], 3, 0),
        ("exactly one full row", [[1, 2, 3]], 3, 0),
        ("a long document is cut", [[1, 2, 3, 4, 5, 6, 7], [8]], 3, 0),
        ("first fit goes back to an earlier row", [[1, 1, 1], [2, 2, 2, 2], [3], [4], [5]], 5, 0),
        ("pad_id is also a token", [[0, 0, 4], [0]], 6, 0),
        ("both pieces of one document share a row", [[1, 2, 3, 4, 5], [9, 9]], 4, 7),
        ("one-token rows", [[1, 2], [3]], 1, 0),
        ("random", many, 32, -1),
    ]
    return [{"_name": n, "docs": d, "seq_len": s, "pad_id": p} for n, d, s, p in cases]


def build() -> Problem:
    return Problem(
        slug="pack_sequences", title="Pack documents into training rows", difficulty="hard",
        summary="Pack token sequences into fixed rows with labels, positions and a mask that keeps documents apart.",
        params=["docs", "seq_len", "pad_id"],
        reference=reference, functional_cases=functional_cases, compare=compare,
    )
