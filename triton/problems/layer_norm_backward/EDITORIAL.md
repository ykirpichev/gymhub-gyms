#### The idea
Programs own groups of rows: write `dX` per row and keep running column sums; a second kernel adds the partial column sums.

#### A solution
```python
import torch
import triton
import triton.language as tl


@triton.jit
def ln_bwd_dx_kernel(x, dy, gamma, mean, rstd, dx, part_dg, part_db, rows, cols,
                     ROWS_PER_PROG: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    g = tl.load(gamma + offs, mask=mask, other=0.0)
    dg = tl.zeros((BLOCK,), dtype=tl.float32)   # this program's share of dgamma and dbeta
    db = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in range(0, ROWS_PER_PROG):
        row = pid * ROWS_PER_PROG + i
        if row < rows:
            base = row.to(tl.int64) * cols
            xv = tl.load(x + base + offs, mask=mask, other=0.0)
            dyv = tl.load(dy + base + offs, mask=mask, other=0.0)
            xhat = (xv - tl.load(mean + row)) * tl.load(rstd + row)
            wdy = dyv * g
            c1 = tl.sum(xhat * wdy, axis=0) / cols
            c2 = tl.sum(wdy, axis=0) / cols
            tl.store(dx + base + offs, (wdy - xhat * c1 - c2) * tl.load(rstd + row), mask=mask)
            dg += dyv * xhat
            db += dyv
    tl.store(part_dg + pid * cols + offs, dg, mask=mask)
    tl.store(part_db + pid * cols + offs, db, mask=mask)


@triton.jit
def ln_bwd_sum_kernel(part_dg, part_db, dgamma, dbeta, parts, cols, BLOCK_P: tl.constexpr, BLOCK_C: tl.constexpr):
    offs_c = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    cmask = offs_c < cols
    dg = tl.zeros((BLOCK_C,), dtype=tl.float32)
    db = tl.zeros((BLOCK_C,), dtype=tl.float32)
    for p in range(0, parts, BLOCK_P):
        offs_p = p + tl.arange(0, BLOCK_P)
        m = (offs_p[:, None] < parts) & cmask[None, :]
        dg += tl.sum(tl.load(part_dg + offs_p[:, None] * cols + offs_c[None, :], mask=m, other=0.0), axis=0)
        db += tl.sum(tl.load(part_db + offs_p[:, None] * cols + offs_c[None, :], mask=m, other=0.0), axis=0)
    tl.store(dgamma + offs_c, dg, mask=cmask)
    tl.store(dbeta + offs_c, db, mask=cmask)


def solve(X, dY, gamma, mean, rstd, dX, dgamma, dbeta, rows, cols):
    rows_per_prog = 16
    parts = triton.cdiv(rows, rows_per_prog)
    part_dg = torch.empty(parts, cols, device=X.device, dtype=torch.float32)
    part_db = torch.empty(parts, cols, device=X.device, dtype=torch.float32)
    ln_bwd_dx_kernel[(parts,)](X, dY, gamma, mean, rstd, dX, part_dg, part_db, rows, cols,
                               ROWS_PER_PROG=rows_per_prog, BLOCK=triton.next_power_of_2(cols))
    BLOCK_C = 64
    ln_bwd_sum_kernel[(triton.cdiv(cols, BLOCK_C),)](part_dg, part_db, dgamma, dbeta, parts, cols,
                                                    BLOCK_P=32, BLOCK_C=BLOCK_C)
```

#### What it costs
Two reads of `rows × cols` floats and one write, plus small partial sums: about 12 bytes per element.

#### Against torch.compile
One read of `X` and `dY` against more than one in the generated kernels.

#### Pitfalls
- Using `BLOCK` instead of `cols` in the means.
- Masked lanes that are not zero: they change both row means.
- One program per row with atomics for the column sums: correct but slow under contention.
