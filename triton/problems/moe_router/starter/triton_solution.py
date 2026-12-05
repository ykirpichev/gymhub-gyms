# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def router_kernel(logits_ptr, weights_ptr, ids_ptr, T, E, BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.arange(0, BLOCK_E)
    # Your code: load a BLOCK_T x BLOCK_E tile (pad with -inf), pick the two largest per row,
    # and write their ids and the softmax of the two logits.


def solve(logits: torch.Tensor, weights: torch.Tensor, ids: torch.Tensor, T: int, E: int) -> None:
    BLOCK_E = max(2, triton.next_power_of_2(E))
    BLOCK_T = max(1, 4096 // BLOCK_E)
    router_kernel[(triton.cdiv(T, BLOCK_T),)](logits, weights, ids, T, E, BLOCK_T=BLOCK_T, BLOCK_E=BLOCK_E)
