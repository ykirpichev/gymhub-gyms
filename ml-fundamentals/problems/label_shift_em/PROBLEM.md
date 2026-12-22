# Estimate this month's class mix

A triage model was trained last winter on the class mix `source` (one share per class). It now scores this month's unlabelled patients: `probs[i][c]` is its probability of class `c` for patient `i`. Assume label shift: each class still looks the same, only the mix has changed.

1. Estimate the new mix. Start from `source`. In each step, correct every row (multiply `probs[i][c]` by `mix[c] / source[c]` and normalize the row), then set `mix` to the average of the corrected rows. Stop when no share moves by more than `1e-12`, or after 100,000 steps.
2. With the final mix, correct every row and count the patients whose most probable class changed. Break ties by the lower class index.

Return `[mix, changed]`; shares are checked to within 0.0001. A class may have a source share of 0. The model gives it probability 0, and its share stays 0. Every row has a class with positive probability and positive source share.
