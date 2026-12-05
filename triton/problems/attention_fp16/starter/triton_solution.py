import torch
import triton
import triton.language as tl


@triton.jit
def attention_fp16_kernel(q, k, v, o, T, d, scale,
                          BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    # tl.dot of two FP16 blocks accumulates in FP32 on Tensor Cores. Keep m, l and acc in tl.float32.
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, O: torch.Tensor, G: int, T: int, d: int
) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
