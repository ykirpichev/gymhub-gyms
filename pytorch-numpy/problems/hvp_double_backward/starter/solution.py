import torch


def solve(
    A: list[list[float]],
    x: list[float],
    v: list[float],
) -> tuple[float, list[float], list[float]]:
    """A (M, D), x and v (D,). Return the scalar objective, gradient and Hessian-vector product."""
    raise NotImplementedError
