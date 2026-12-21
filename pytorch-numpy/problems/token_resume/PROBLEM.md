# The third step after a restart

**Token classifier, part 4.** Yesterday's run stopped after two updates. Its model looks identical after a restart, yet its third step diverges. What did the checkpoint miss?

Implement `solve(bias, optimizer, rng)` to save a snapshot and `restore(state, bias, optimizer, rng)` to load one. The state is an independent dictionary in memory. You can choose its keys. Restore the **existing** scalar parameter, SGD optimizer with momentum and CPU generator in place. This exercise needs no files.

At each step the trainer samples two of the five sequences with `torch.randperm(5, generator=rng)[:2]`, computes the mean loss on their real tokens and updates the bias. The grader saves after two steps, continues training, then restores into fresh objects with different initial settings. It compares the next sequence IDs, pre-update loss and post-update bias against uninterrupted training.

The starter stores a live parameter and forgets both momentum and data order. Fix each omission. A real training job may also need scheduler, sampler position, scaler and other random states.
