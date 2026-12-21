import torch

from gpu_gym.inputs import cuda_empty, cuda_rand, cuda_tensor
from gpu_gym.spec import Param, Problem


def reference(X, Y, rows, cols):
    Y.copy_(torch.softmax(X.double(), dim=-1).float())


_KERNEL = None


def _teammate_kernel():
    """Built on first use, so machines without Triton can still load this grader."""
    global _KERNEL
    if _KERNEL is None:
        import triton
        import triton.language as tl

        @triton.jit
        def _teammate_softmax(x_ptr, y_ptr, cols, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            offs = tl.arange(0, BLOCK)
            mask = offs < cols
            x = tl.load(x_ptr + row * cols + offs, mask=mask, other=0.0)   # the bug: padding loads as 0
            x = x - tl.max(x, axis=0)
            e = tl.where(mask, tl.exp(x), 0.0)                             # padding kept out of the sum
            tl.store(y_ptr + row * cols + offs, e / tl.sum(e, axis=0), mask=mask)

        _KERNEL = (_teammate_softmax, triton.next_power_of_2)
    return _KERNEL


def buggy(X, Y, rows, cols):
    """The teammate's kernel, as the statement shows it."""
    kernel, next_pow2 = _teammate_kernel()
    kernel[(rows,)](X, Y, cols, BLOCK=next_pow2(cols))


def _case(rows, cols, seed, name, low=-4.0, high=4.0):
    return {"_name": name, "X": cuda_rand(rows, cols, seed=seed, low=low, high=high), "Y": cuda_empty(rows, cols),
            "rows": rows, "cols": cols}


def functional_cases():
    """The tests in the teammate's PR: the kernel passes every one."""
    known = {"_name": "example", "X": cuda_tensor([1.0, 2.0, 3.0], (1, 3)), "Y": cuda_empty(1, 3), "rows": 1, "cols": 3}
    return [
        known,
        _case(4, 100, 1, "4x100"),
        _case(8, 128, 2, "8x128"),
        _case(2, 1000, 3, "2x1000, every value negative", low=-9.0, high=-1.0),
        _case(2, 512, 4, "2x512, values near -1000", low=-1010.0, high=-990.0),
    ]


def build() -> Problem:
    return Problem(
        slug="softmax_break_it",
        title="Find a counterexample for masked softmax",
        difficulty="medium",
        summary="Find an input that exposes a masking error in a row softmax kernel.",
        atol=1e-4,
        rtol=1e-4,
        params=[
            Param("X", "tensor"),
            Param("Y", "tensor", output=True),
            Param("rows", "int"),
            Param("cols", "int"),
        ],
        reference=reference,
        functional_cases=functional_cases,
        performance_case=None,
        buggy=buggy,
        max_case_elements=1 << 20,
    )
