#### Approach

Invert the closed-form forward process to estimate the clean data from the predicted noise, then apply the forward
process again at the target level with the **same** noise. No fresh randomness is added, so the sampler is
deterministic: the same starting noise always yields the same image, which makes interpolation in noise space and
image editing by inversion possible.

Because each step only needs `ᾱ` at two levels, you can choose any decreasing subsequence of the training schedule:
25 or 50 steps instead of 1,000. DDPM's ancestral step is this formula plus fresh noise with a particular variance;
DDIM's `η` parameter interpolates between the two.

**Interview focus:** predicted `x0`, re-noising, and why steps can be skipped.
