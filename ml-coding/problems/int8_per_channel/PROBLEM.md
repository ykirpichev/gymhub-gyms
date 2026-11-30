# Per-channel int8 quantization

Quantize a weight matrix `w` (`out × in`, nested lists) to int8, one scale per output row:

- `scale[r] = max(|w[r]|) / 127`, or `1.0` for a row of zeros;
- `q[r][c] = clip(np.round(w[r][c] / scale[r]), -127, 127)` (NumPy's rounding: halves go to the even integer);
- the reconstruction is `q · scale`.

Return `[q, scales, max_error]`: `q` as nested lists of Python ints, the scales, and the largest absolute difference
between `w` and its reconstruction.
