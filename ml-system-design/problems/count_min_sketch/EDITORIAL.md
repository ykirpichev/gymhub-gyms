#### Approach

A table and a hash per row. The minimum over rows picks the row where the key collided least.

#### Error bound

Each counter holds the key's true count plus whatever else hashed there. Over a stream of `N` items, the expected
extra in one row is `N / w`; by Markov's inequality it exceeds `e N / w` with probability at most `1/e`, and the
minimum of `d` independent rows exceeds it with probability at most `e^{-d}`. So `w = e / ε` and `d = ln(1/δ)` give
error at most `εN` with probability `1 − δ`. The error is relative to the whole stream, so the sketch is accurate for
heavy hitters and useless for rare keys, which is exactly what trending and popularity features need.

#### In a design

Count-min sketches power "trending now" lists, rate limits per key and frequency caps in ads, in memory that does not
grow with the number of keys. They merge by adding tables, so per-minute sketches can be summed into a sliding hour.
