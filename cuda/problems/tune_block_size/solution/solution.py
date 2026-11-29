def solve(configs, max_warps, max_blocks, regs_per_sm, smem_per_sm):
    warps, limiters = [], []
    for threads, regs, smem in configs:
        wpb = (threads + 31) // 32
        regs_per_warp = (regs * 32 + 255) // 256 * 256
        limits = [
            ("warps", max_warps // wpb),
            ("registers", (regs_per_sm // regs_per_warp) // wpb),
            ("smem", smem_per_sm // smem if smem else float("inf")),
            ("blocks", max_blocks),
        ]
        blocks = min(limit for _, limit in limits)
        warps.append(blocks * wpb)
        limiters.append(next(name for name, limit in limits if limit == blocks))
    best = -1
    for i, w in enumerate(warps):
        if best < 0 or w > warps[best]:
            best = i
    return [best, warps, limiters]
