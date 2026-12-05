import torch
import triton
import triton.language as tl


@triton.jit
def router_kernel(logits_ptr, weights_ptr, ids_ptr, T, E, BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    # The work: load a BLOCK_T x BLOCK_E tile (pad with -inf), pick the two largest per row,
    # and write their ids and the softmax of the two logits.
    pass


def solve(logits: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, T: int, E: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
