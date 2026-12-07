"""A tiny LLM inference server, simulated: requests queue, get batched for prefill, hold KV-cache
blocks while they decode, and report latency histograms per worker. See TEAM.md."""
