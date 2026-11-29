#### Approach

A direct translation. The `(step + 1)` in the warmup makes the first step non-zero (a zero learning rate wastes a step),
and the `max(1, …)` guards the division when there are no decay steps.

#### Why this shape

Warmup gives Adam's second-moment estimate time to settle before steps get large. Cosine decay spends most of the run
near the peak and anneals smoothly at the end, which in practice beats step decay. A floor (`min_lr`, often a tenth of
the peak) keeps late steps useful. Recent large runs also use **warmup-stable-decay**: flat at the peak, then a short
decay, which makes it cheap to continue training from a checkpoint taken before the decay.

**Interview focus:** off-by-one at the warmup boundary; the reason for warmup with Adam.
