# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def ce_bwd_kernel(logits_ptr, targets_ptr, dlogits_ptr, V, inv_rows, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    # Pass 1: walk the row in chunks of BLOCK for its max and sum of exponentials.
    # Pass 2: walk it again and write (softmax - onehot) * inv_rows.


def solve(logits: torch.Tensor, targets: torch.Tensor, dlogits: torch.Tensor, rows: int, V: int) -> None:
    BLOCK = min(4096, triton.next_power_of_2(V))
    ce_bwd_kernel[(rows,)](logits, targets, dlogits, V, 1.0 / rows, BLOCK=BLOCK)
