# Steps per epoch on four GPUs

A dataset has 50,000 samples. Training runs on 4 GPUs, each with `DistributedSampler(drop_last=False)` and a `DataLoader(batch_size=128, drop_last=False)`. With one update per batch and no gradient accumulation, how many optimizer steps does each GPU take per epoch?
