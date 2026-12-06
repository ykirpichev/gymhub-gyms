# Simulate a dynamic loss scaler

A dynamic loss scaler keeps a scale `S` and a counter of good steps. At each step, with `S` as it is at the start of the step:

- If the step's gradients overflowed: the optimizer step is **skipped**, `S = S * backoff_factor`, and the counter resets to 0.
- Otherwise the step runs and the counter goes up by 1. If the counter reaches `growth_interval`, `S = S * growth_factor` and the counter resets to 0.

Write `solve(overflow, init_scale, growth_factor, backoff_factor, growth_interval)` where `overflow` is a list of booleans, one per step. Return `[scales, skipped, final_scale]`:

- `scales`: the scale used at each step (before that step's update),
- `skipped`: the indices of skipped steps,
- `final_scale`: the scale after the last step.

```
solve([True, False, False, False], 65536.0, 2.0, 0.5, 2)
->  [[65536.0, 32768.0, 32768.0, 65536.0], [0], 65536.0]
```

#### What interviewers look for

- The asymmetry: back off at once on one overflow, grow only after a long clean run.
- Knowing that a skipped step is normal early in training (the scale is searching), and a run of skipped steps later is a symptom.

#### Follow-ups

- Why start the scale high (65536) instead of at 1?
- With `growth_interval = 2000`, how many steps does it take to recover after a spike halves the scale three times?
- Why does a learning-rate scheduler need to know about skipped steps?
