import torch
import triton
import triton.language as tl


@triton.jit
def moe_matmul_kernel(
    x,
    w,
    y,
    order,       # token ids sorted by expert
    tile_expert, # expert of each row tile
    tile_start,  # first position in `order` of each row tile
    tile_end,    # end of that expert's group in `order`
    K,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Use tl.dot(a, b, input_precision="ieee"). The default TF32 is not accurate enough.
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(
    X: torch.Tensor,
    expert: torch.Tensor,
    W: torch.Tensor,
    Y: torch.Tensor,
    T: int,
    E: int,
    K: int,
    N: int,
) -> None:
    # Group the tokens by expert, then build one entry per row tile of each group.
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
