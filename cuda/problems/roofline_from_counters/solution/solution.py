def solve(
    metrics: dict[str, float],
    peak_gflops: float,
    peak_gbps: float,
) -> list[float | int | str]:
    flops = (metrics["smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"]
             + metrics["smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"]
             + 2 * metrics["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"])
    nbytes = metrics["dram__bytes_read.sum"] + metrics["dram__bytes_write.sum"]
    intensity = flops / nbytes
    achieved = flops / metrics["gpu__time_duration.sum"]
    memory_roof = peak_gbps * intensity
    attainable = min(peak_gflops, memory_roof)
    bound = "memory" if memory_roof < peak_gflops else "compute"
    return [intensity, achieved, attainable, bound, 100 * achieved / attainable]
