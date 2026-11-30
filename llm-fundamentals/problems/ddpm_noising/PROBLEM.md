# Noise an image to step t

Sample the DDPM forward process in closed form. `betas` lists `β_0 … β_{T−1}`; for a step `t` (0-based),
`ᾱ_t = Π_{s=0..t} (1 − β_s)`. Given clean data `x0` and noise `eps` (lists of the same length), return
`[x_t, abar]` with `x_t = sqrt(ᾱ_t) · x0 + sqrt(1 − ᾱ_t) · eps`.
