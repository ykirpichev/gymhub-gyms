# How to answer a breadth question

A breadth round moves fast: many questions, a few minutes each. Interviewers look for a short correct answer and for the next level of detail when they push.

Take "What is regularization?":

1. **Definition.** "Anything that gives up some training fit to generalize better."
2. **Mechanism.** "L2 adds `λ‖w‖²`. Its gradient is `2λw`, so weights shrink on every step. It equals a Gaussian prior on the weights."
3. **Trade-off.** "More bias, less variance. L1 also removes features, but it is unstable when they are correlated."
4. **Evidence.** "I'd turn it up if training error is low and validation error is much higher, and pick `λ` by cross-validation."

Stop after the second point and let them ask. For "The model does X, what do you do?", order your hypotheses by how cheap they are to check: the data and the split, then the metric, then the training loop, then the model. For each one, name the observation that would confirm it.

Say it out loud with a timer. Reading an answer and producing one are different skills.
