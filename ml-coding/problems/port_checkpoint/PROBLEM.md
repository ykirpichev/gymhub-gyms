# Port a checkpoint to your own model

You want to run published weights in your own decoder. The shapes can all match while the output is nonsense, because two codebases store the same model differently. Write the conversion.

`solve(ckpt, config)` takes a dict from name to nested list and returns the weights for your model.

`config` has `n_layers`, `d_model` (`D`), `n_heads` (`H`), `n_kv_heads` (`G`), `head_dim` (`d`, even), `hidden` (`F`) and `vocab_size` (`V`).

| Checkpoint name | Shape | Goes to |
|---|---|---|
| `model.embed_tokens.weight` | `V' × D`, `V' >= V` | `wte`: `V × D` |
| `model.norm.weight` | `D` | `g_final` |
| `lm_head.weight` (may be missing) | `V' × D` | `head`: `D × V` |
| `model.layers.{i}.input_layernorm.weight` | `D` | `g1` |
| `model.layers.{i}.post_attention_layernorm.weight` | `D` | `g2` |
| `model.layers.{i}.self_attn.q_proj.weight` | `H·d × D` | `wq`: `D × H·d` |
| `model.layers.{i}.self_attn.k_proj.weight` | `G·d × D` | `wk`: `D × G·d` |
| `model.layers.{i}.self_attn.v_proj.weight` | `G·d × D` | `wv`: `D × G·d` |
| `model.layers.{i}.self_attn.o_proj.weight` | `D × H·d` | `wo`: `H·d × D` |
| `model.layers.{i}.mlp.gate_up_proj.weight` | `2F × D` | `w_gate`, `w_up`: `D × F` each |
| `model.layers.{i}.mlp.down_proj.weight` | `D × F` | `w_down`: `F × D` |

Return `{"wte", "g_final", "head", "blocks"}`, where `blocks` is a list of dicts with the keys from the rows above. All values are float64 arrays.

**What differs**

- The checkpoint computes `W @ x`; your model computes `x @ W`.
- The first `F` rows of `gate_up_proj` are the gate, the rest are the up projection.
- The embedding was padded to a round number of rows. Your model wants the first `V`.
- Without `lm_head.weight`, the output matrix is tied to the embedding.
- **Rotary pairs.** Within one head, the checkpoint's model rotates coordinate `j` together with coordinate `j + d/2`, at frequency `j`. [Yours](#/gym/ml-coding/rope_apply) rotates `2j` together with `2j + 1` at frequency `j`. Reorder the outputs of the projections that are rotated, so that attention scores come out equal.

**Refuse bad input.** Raise `ValueError` for a missing name, a name you do not know, or a wrong shape. Names that end in `rotary_emb.inv_freq` are known and ignored.

For `d = 4`, one head's outputs `[a, b, c, e]` in the checkpoint are `[a, c, b, e]` in your model.

**Follow-ups** (answered in the worked solution)

- The conversion runs without errors. How do you prove that it is right?
- Values are not rotated. Why is it still correct to leave `v_proj` and `o_proj` in the old order?
