def solve(
    threads: int,
    regs: int,
    smem: int,
    max_warps: int,
    max_blocks: int,
    regs_per_sm: int,
    smem_per_sm: int,
) -> list[float]:
    warps = (threads + 31) // 32
    regs_per_warp = (regs * 32 + 255) // 256 * 256
    limits = [max_warps // warps, max_blocks, (regs_per_sm // regs_per_warp) // warps]
    if smem:
        limits.append(smem_per_sm // smem)
    blocks = min(limits)
    return [blocks, round(blocks * warps / max_warps, 4)]
