#### Approach

Keep `m` and `v` as arrays, loop over the gradients, and apply the five lines of the statement. The bias corrections
use the step number starting at 1. The decay term `lr · wd · w` uses `w` before the update, which is what PyTorch's
`AdamW` does (it multiplies `w` by `1 − lr · wd` first).

#### Why decoupled decay

With L2 regularization you would add `wd · w` to `g`. That term then goes through `m / √v`: for a parameter whose
gradients are large, `√v` is large and the decay is divided away. AdamW keeps the decay out of the adaptive
statistics, so every parameter decays at the same rate `lr · wd`.

The test with gradients 1 and 1000 shows the other half of Adam: both coordinates move by the same amount, because
Adam normalizes by the running RMS of each coordinate's gradient.

**Interview focus:** the bias correction and its step index; L2 versus decoupled decay.
