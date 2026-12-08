import torch
import triton
import triton.language as tl

# This softmax already gives the right answers, but Submit says "too slow": it is three kernels, about
# 1.25x torch.compile's time, and the exercise counts as solved at torch.compile's time or better.
# Bench it, then follow the Ladder above the statement to make it fast.

CHUNK = 256


@triton.jit
def row_max_kernel(x, maxes, cols, CHUNK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    m = tl.full((CHUNK,), float("-inf"), dtype=tl.float32)
    for start in range(0, cols, CHUNK):
        offs = start + tl.arange(0, CHUNK)
        m = tl.maximum(m, tl.load(x + row * cols + offs, mask=offs < cols, other=float("-inf")))
    tl.store(maxes + row, tl.max(m, axis=0))


@triton.jit
def exp_sum_kernel(x, y, maxes, sums, cols, CHUNK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    m = tl.load(maxes + row)
    s = tl.zeros((CHUNK,), dtype=tl.float32)
    for start in range(0, cols, CHUNK):
        offs = start + tl.arange(0, CHUNK)
        mask = offs < cols
        e = tl.exp(tl.load(x + row * cols + offs, mask=mask, other=float("-inf")) - m)
        tl.store(y + row * cols + offs, e, mask=mask)
        s += e
    tl.store(sums + row, tl.sum(s, axis=0))


@triton.jit
def normalize_kernel(y, sums, cols, CHUNK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    s = tl.load(sums + row)
    for start in range(0, cols, CHUNK):
        offs = start + tl.arange(0, CHUNK)
        mask = offs < cols
        tl.store(y + row * cols + offs, tl.load(y + row * cols + offs, mask=mask) / s, mask=mask)


def solve(X: torch.Tensor, Y: torch.Tensor, rows: int, cols: int) -> None:
    maxes = torch.empty(rows, device=X.device, dtype=torch.float32)
    sums = torch.empty(rows, device=X.device, dtype=torch.float32)
    row_max_kernel[(rows,)](X, maxes, cols, CHUNK=CHUNK)
    exp_sum_kernel[(rows,)](X, Y, maxes, sums, cols, CHUNK=CHUNK)
    normalize_kernel[(rows,)](Y, sums, cols, CHUNK=CHUNK)
