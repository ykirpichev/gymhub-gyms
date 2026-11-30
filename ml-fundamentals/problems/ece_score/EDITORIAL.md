#### Approach

Group by bin, then a weighted sum of absolute gaps. The `min(…, bins − 1)` puts a confidence of 1.0 in the top bin
instead of a bin that does not exist.

#### Reading it

An ECE of 0.45 on the second test says the model claims 95% and delivers 50%. With one bin, ECE collapses to the gap
between mean confidence and accuracy, which can be zero for a badly calibrated model whose errors cancel; more bins
see more, but each bin then has fewer examples and a noisier estimate. Report ECE with a reliability diagram, and
prefer the log loss or the Brier score when you need a single proper scoring rule.
