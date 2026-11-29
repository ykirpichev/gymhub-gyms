#### Approach

Sum the squares of every element of every tensor, take one square root, and scale everything by the same factor. One
factor for all tensors keeps the direction of the update and only shortens it. PyTorch's `clip_grad_norm_` does the
same and returns the pre-clip norm, which is the number to log: spikes in it are the first sign of instability.

#### Pitfalls

- A norm per tensor (that is a different algorithm, and it changes the direction).
- Clipping before gradient accumulation is finished, or before unscaling in mixed precision: clip the true,
  complete gradient.

**Interview focus:** global versus per-tensor clipping; what you log.
