# A hang at the end of the epoch

A DDP job on 4 GPUs runs fine for the whole epoch and then hangs on the last step: ranks 0, 1 and 2 are stuck inside `loss.backward()`, and rank 3 has already moved on to the validation loop. Each rank reads its own list of files with an `IterableDataset`, and the lists are slightly different lengths. What is happening?
