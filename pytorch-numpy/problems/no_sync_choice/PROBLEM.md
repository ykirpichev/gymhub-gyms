# Gradient accumulation under DDP

Each DDP rank processes four equal-size micro-batches per update. Each loss is a mean. Clear gradients once, keep only one forward graph at a time and synchronize gradients only on the final micro-batch. Which loop yields the full-batch mean gradient?
