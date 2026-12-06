# Every sample four times

An `IterableDataset` reads a list of 100 shard files in its `__iter__`. With `num_workers=0` an epoch has 1 million samples; with `num_workers=4` it has 4 million. What is the right fix?
