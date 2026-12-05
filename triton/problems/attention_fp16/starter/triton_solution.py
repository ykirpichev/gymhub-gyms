# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def attention_fp16_kernel(q, k, v, o, T, d, scale,
                          BLOCK_N: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr):
    qt = tl.program_id(0)  # query tile
    g = tl.program_id(1)   # group
    # tl.dot of two FP16 blocks accumulates in FP32 on Tensor Cores. Keep m, l and acc in tl.float32.


def solve(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, O: torch.Tensor, G: int, T: int, d: int
) -> None:
    block_n, block_m = 16, 16  # larger tiles need masks when T is not a multiple of them
    scale = 1.0 / d**0.5
    grid = (triton.cdiv(T, block_n), G)
    attention_fp16_kernel[grid](Q, K, V, O, T, d, scale, block_n, block_m, d)
