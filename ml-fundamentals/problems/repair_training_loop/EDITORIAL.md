1. Validation rows were standardized with their own statistics.
2. The range `n − batch + 1` dropped the last short batch.
3. After that fix, dividing by `batch` instead of `len(yb)` makes the short batch count too little.
4. The bias had weight decay.
5. The velocities were reset every epoch, which throws the momentum away on small datasets.
6. `best = (W, b)` stored references, and `W -= …` changed them in place. The "best" checkpoint was always the last epoch. In PyTorch the same bug is `best = model.state_dict()` without a copy.

The `<=` in the checkpoint test compares a loss with a list that already contains it. It works, except that a tie takes the later epoch.

None of the six stops the loss from falling, which is why a falling loss is weak evidence. The strong test is a comparison with a trusted implementation on a tiny input, as this grader does.
