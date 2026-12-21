# Recompute instead of store

Training fits in memory with micro-batch size 1 but runs out of memory at 4. A profile attributes most memory use to activations. How will checkpointing every transformer block affect memory and compute?
