# Lesson: building something bigger than one function

**Interview warm-up**

A training loop logs the weight before every update. A teammate uses the final log entry to reconstruct the exported model. At which instant does the loop record each value?

A take-home or a "build a small GPT" round is judged less on cleverness than on whether the thing is *right* and
whether you can show that it is. ML code fails silently: a transposed head, a missing shift or a leaked statistic still
produces a falling loss curve. The habits below are how practitioners catch those bugs before they cost a training run.

##### Build from verified pieces

Write each component as a pure function with a test of its own (the earlier tracks are exactly that list): attention,
norms, the MLP, the loss, the optimizer step. Then assemble. When the assembled model is wrong, the pieces are not
suspects any more.

##### Test with cases you can compute by hand

- **Zero branches.** With an output projection of zeros a residual block is the identity.
- **One token.** Causal attention over one position returns its own value vector.
- **Symmetry.** Permuting the batch permutes the output; shifting a LayerNorm input row changes nothing.
- **Known losses.** An untrained classifier over `C` classes starts near `ln C`; a model that copies its input (a
  missing shift) reaches zero loss too fast.
- **Overfit one batch.** A correct model and optimizer drive the loss on 8 examples to nearly zero in a few hundred
  steps. If not, something between the loss and the parameters is broken.

##### Compare with a reference

Load the same weights into a reference implementation (PyTorch, a Hugging Face model, or a slow loop you trust) and
compare outputs to `1e-5` in float64. For gradients, compare with central differences. Most porting bugs (RoPE pairing,
`[out, in]` versus `[in, out]` weight layouts, LayerNorm's `eps`) show up immediately.

##### Report like an engineer

State the setup (data, sizes, seeds), what you verified and how, the results with the numbers, and what you would do
next. A short honest report with a test list beats a long one with a single loss plot.

The two coding exercises below are graded here. The three projects after them are larger and self-checked: each has
a checklist, and you tick items as you finish them.
