#### Approach

Average over runs to get the expected prediction at each point; its squared distance from the truth is the bias²,
and the spread of the runs around it is the variance. Expected squared error at a point is
`bias² + variance + noise`, and the noise term is what `truth` (noise-free) leaves out.

The last two tests are a flexible and a rigid model on the same targets: the flexible one has low bias and visible
variance, the rigid one almost no variance and a large bias. Averaging many flexible models (bagging) keeps the low
bias and divides the variance, which is the whole argument for random forests.

**Interview focus:** the definitions as expectations over training sets, and what bagging and boosting each attack.
