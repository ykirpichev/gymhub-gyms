#### Approach

Two independent pools, each sized by its own bottleneck: prompt tokens per second for prefill, output tokens per second
for decode. The capacities come from benchmarks on your model and hardware at the batch size that meets the TPOT
target, not from the roofline alone.

The workloads differ sharply: RAG (long contexts, short answers) needs mostly prefill capacity, while long-form
generation needs mostly decode. That asymmetry is the economic argument for disaggregation: a single pool must be
sized for the worse of both. With prefix caching, only the uncached part of each prompt counts as prefill load.

**Interview focus:** separating the two loads, headroom, and how the workload shape changes the fleet.
