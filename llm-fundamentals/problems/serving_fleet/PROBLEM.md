# Size a serving fleet

Size a disaggregated deployment for peak traffic of `rps` requests per second, each with `prompt` input tokens and
`output` generated tokens. One prefill GPU processes `prefill_tps` prompt tokens per second, and one decode GPU
generates `decode_tps` output tokens per second at a batch size that meets the latency target. Plan for a headroom
factor `headroom` (for example 0.7: run GPUs at 70% of capacity at peak).

Return `[prefill_gpus, decode_gpus, total]`, where each count is `ceil(load / (capacity · headroom))`.
