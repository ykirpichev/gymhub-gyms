# Silent attention bugs

A causal attention layer uses `T = H = d = 4`. After splitting, each head has shape `(T, d)`. Try each edit independently with generic nonzero inputs. Which edits can keep the expected output shape while giving incorrect values, including NaNs? Assume NumPy warnings do not raise exceptions. **Select all that apply.**
