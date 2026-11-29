#### Approach

A cumulative product of `1 − β` up to `t`, then one line. Training samples `t` uniformly, noises a batch with this
formula in one shot, and regresses the network on `eps`; that the forward process needs no loop is what makes
diffusion training as cheap as any regression.

Note that `x_t` has (nearly) unit variance at every step when `x0` does: the `sqrt(ᾱ)` and `sqrt(1 − ᾱ)` factors are a
variance-preserving mix, which is why the process ends at a standard Gaussian you can sample from.

**Interview focus:** the closed form and why it makes training cheap.
