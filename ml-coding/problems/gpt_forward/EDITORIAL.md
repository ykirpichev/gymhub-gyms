#### Approach

This is the decoder block of the transformer track with GPT-2's choices: LayerNorm with a bias instead of RMSNorm,
learned absolute positions instead of RoPE, a GELU MLP with biases instead of SwiGLU, and the unembedding tied to the
embedding (`logits = h @ wte.T`). Keep the same skeleton: embed, loop over blocks with two residual additions each,
final norm, project.

Build it in this order and test each stage: the zero-block model first (the first test), then one block with one head,
then two heads, then a stack. The one-token test exercises the mask's edge (a single position attends only to itself).

#### Pitfalls

- Forgetting the final LayerNorm before the unembedding: the logits are off by a per-row scale and shift.
- `wpe[tokens]` instead of `wpe[0:T]`: positions indexed by token id.
- Using exact GELU (`erf`) when the model was trained with the `tanh` approximation, or the reverse: differences of
  about `1e-3`, enough to fail a reference comparison and to look like a different bug.

**Interview focus:** the full data flow, the tied unembedding, and a testing plan.

**Follow-ups:** How would you generate text with it? (Greedy or sampled decoding over the last row of logits, with a
KV cache so each step only processes the new token.) Count its parameters as a function of `V`, `D`, `F` and the
number of blocks.
