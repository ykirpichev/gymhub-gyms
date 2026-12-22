# Repair a training loop

This loop trains a softmax classifier. The loss goes down and nobody noticed that it has **six bugs**. Fix it so that it does what this specification says.

- **Features.** Standardize with the mean and standard deviation of the *training* rows, and apply the same numbers to the validation rows. A column with standard deviation 0 is only centered.
- **Batches.** Each epoch goes through the training rows in order, in batches of `batch` rows. The last batch may be smaller and is used.
- **Gradient.** The mean over the rows of the batch, plus `decay · W` for the weights. Biases have no weight decay.
- **Momentum.** `v = 0.9·v + gradient`, `W = W − lr·v`. The velocities start at 0 and live for the whole training.
- **Checkpoint.** After every epoch compute the mean validation cross-entropy. Return the weights and biases of the epoch with the lowest one (the first on a tie) and the list of validation losses.

Weights start at 0. Return `[W, b, losses]`.
