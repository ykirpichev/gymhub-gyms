from typing import TypedDict


class SMLimits(TypedDict):
    max_blocks: int
    max_threads: int
    max_threads_per_block: int
    registers: int
    shared: int


def solve(
    threads_per_block: int,
    regs_per_thread: int,
    smem_per_block: int,
    sm: SMLimits,
) -> tuple[int, float, str]:
    """Return (blocks_per_sm, occupancy, limiter)."""
    pass
