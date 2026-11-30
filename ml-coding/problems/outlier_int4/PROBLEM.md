# One outlier, one scale

The row `[0.1, -0.2, 0.05, 8.0]` is quantized to symmetric int4 (levels −7 to 7) with **one** scale for the whole row,
`s = max|w| / 7`. How many of the four weights become 0?
