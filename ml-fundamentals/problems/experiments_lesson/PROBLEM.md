# Lesson: is the improvement real?

"Model B is 0.8 points better than model A" is not a result until you know how much the number would move on another
test set. Senior interviews probe this directly: how many examples do you need, how do you compare two models, why did
the online test disagree with the offline one?

##### A metric is an estimate

Accuracy on `n` independent test examples is a mean of Bernoulli variables, with standard error
$\sqrt{p(1 - p)/n}$. At `p = 0.85` and `n = 400` that is 1.8 points, and a 95% interval is about ±3.5 points. Two
models 1 point apart on 400 examples are indistinguishable. The interval halves only when `n` quadruples.

##### Compare models on the same examples

Two models evaluated on the same test set are **paired**: their errors are correlated (both fail on the hard
examples), so the variance of the *difference* is much smaller than the sum of the two variances. Use a paired method:

- **McNemar's test** for two classifiers: only the examples where they disagree carry information.
- **The paired bootstrap**: resample test examples with replacement, recompute the difference of the metric on each
  resample, and read the interval from the percentiles of those differences. It works for any metric (F1, BLEU,
  nDCG), which is why it is the default in NLP and IR papers.

##### Sizing an A/B test

To detect an absolute lift `δ` on a conversion rate around `p`, at two-sided significance `α` and power `1 − β`, each
arm needs about

$$n \approx \frac{(z_{1-\alpha/2} + z_{1-\beta})^2 \,\big(p_1(1-p_1) + p_2(1-p_2)\big)}{\delta^2}$$

With `α = 0.05` and 80% power the first factor is $(1.96 + 0.84)^2 \approx 7.85$. The `δ²` in the denominator is the
lesson: halving the effect you want to see quadruples the traffic. Two further rules: decide the sample size before
starting (stopping as soon as `p < 0.05` inflates false positives, the **peeking** problem), and randomize by the unit
whose behaviour you measure (users, not page views).

##### Many comparisons

Test 20 independent hypotheses at `α = 0.05` and you expect one false positive even if nothing works. Two corrections:

- **Bonferroni** controls the chance of *any* false positive: test each at `α / m`. Safe and very conservative.
- **Benjamini-Hochberg** controls the **false discovery rate** (the expected share of false positives among the
  discoveries): sort the p-values, find the largest `k` with $p_{(k)} \le k\alpha/m$, and reject the `k` smallest.
  The right tool when you screen many features, segments or model variants.

##### Leakage

Leakage is information at training or evaluation time that will not exist at prediction time. The usual forms:

- **Target leakage:** a feature computed from the label or after the event (the "refund issued" flag in a fraud model).
- **Train-test contamination:** duplicates or near-duplicates across splits; preprocessing (scalers, vocabularies,
  imputers) fitted on all the data; for LLMs, benchmark text in the pretraining corpus.
- **Temporal leakage:** random splits of time-ordered data, so the model trains on the future.
- **Group leakage:** the same patient, user or document in train and test.

The symptom is an evaluation result that is too good, followed by a production result that is not.

##### Distribution shift

| shift | what changes | example |
|---|---|---|
| covariate shift | `p(x)` changes, `p(y given x)` does not | a new camera, a new market |
| label (prior) shift | `p(y)` changes, `p(x given y)` does not | fraud rate doubles during a holiday |
| concept drift | `p(y given x)` changes | what counts as spam evolves |

Covariate shift can be corrected by importance weighting, label shift by re-estimating priors and adjusting
thresholds; concept drift needs fresh labels. Monitor input distributions and prediction distributions in production
even when labels arrive late.

##### Simpson's paradox

A comparison can reverse when you aggregate over groups of different sizes. Always break a surprising overall result
down by the segments that differ between the two arms.

##### Where to go next
- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments*.
- *An Empirical Investigation of Statistical Significance in NLP* (Berg-Kirkpatrick et al.) for the paired bootstrap.
