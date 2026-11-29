# Count a model's parameters

Return the total number of parameters of a decoder-only model described by `cfg`, a dict with:
`vocab`, `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `d_ff`, `mlp` (`"swiglu"` or `"gelu"`) and `tied` (`True`
if the unembedding shares the embedding matrix).

Count, with no biases: per layer the four attention projections (head width `d_model / n_heads`; keys and values have
`n_kv_heads` heads), the MLP (three `d_model × d_ff` matrices for SwiGLU, two for GELU) and two norm vectors of
`d_model`; then the embedding, the unembedding unless tied, and one final norm vector. Return an int.
