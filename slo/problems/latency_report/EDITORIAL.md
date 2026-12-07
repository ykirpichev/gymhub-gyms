#### Idea
Sort once, index by rank. The nearest-rank definition always returns a latency that really happened, which is what most
monitoring systems and this gym's graders report. Interpolating definitions (NumPy's default) give values between two
samples; with few samples the two can differ a lot, so always say which one a dashboard uses.

#### Why unanswered requests matter
Dropping failures before computing a percentile flatters a service: when the slowest requests time out instead of
finishing, the p99 of the *answered* ones goes **down** while users are suffering. Goodput over all requests is the
number that cannot be gamed that way.

#### Complexity
`O(n log n)` for the sort.
