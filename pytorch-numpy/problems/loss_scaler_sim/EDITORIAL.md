#### The idea
A small state machine with two variables, the scale and the count of good steps since the last change. Record
the scale before applying the step's outcome, because that is the scale the step's backward used.

#### A solution
```python
def solve(
    overflow: list[bool],
    init_scale: float,
    growth_factor: float,
    backoff_factor: float,
    growth_interval: int,
) -> list[list[float] | list[int] | float]:
    scale = float(init_scale)
    good = 0
    scales, skipped = [], []
    for i, bad in enumerate(overflow):
        scales.append(scale)
        if bad:
            skipped.append(i)
            scale *= backoff_factor
            good = 0
        else:
            good += 1
            if good == growth_interval:
                scale *= growth_factor
                good = 0
    return [scales, skipped, scale]
```

This is the rule `torch.amp.GradScaler.update()` applies, with its defaults 65536, 2.0, 0.5 and 2000.

#### Reading a real run
Log the scale. A healthy FP16 run shows a few skipped steps at the start while the scale falls from 65536 to
its working level, then rare single skips as it probes upward. A scale that keeps falling toward 1 means the
gradients themselves are `inf` or `NaN` (a bug or a divergence), not a scaling problem.

#### Pitfalls
- Recording the scale after the update.
- Not resetting the counter on an overflow, so the scale grows right back.
