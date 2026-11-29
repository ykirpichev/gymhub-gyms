# Lesson: losses are likelihoods

Most interview questions about losses have one answer underneath: *which noise model are you assuming?* This track
makes that view precise and then asks the practical follow-up: are the probabilities the model outputs worth anything?

##### From a noise model to a loss

Maximum likelihood picks the parameters that make the observed data most probable. Taking the negative log turns the
product over examples into a sum, and each noise model gives a familiar loss:

| assume `y` given `x` is | negative log-likelihood is, up to constants | loss |
|---|---|---|
| Gaussian with fixed variance | $(y - f(x))^2 / 2\sigma^2$ | mean squared error |
| Laplace | $\lvert y - f(x)\rvert / b$ | mean absolute error (median regression) |
| Bernoulli with $p = \sigma(f(x))$ | $-y \log p - (1 - y)\log(1 - p)$ | binary cross-entropy |
| categorical with $p = \text{softmax}(f(x))$ | $-\log p_y$ | cross-entropy |
| Poisson with rate $e^{f(x)}$ | $e^{f(x)} - y f(x)$ | Poisson loss for counts |

This is why MSE is sensitive to outliers (Gaussian tails are thin) and MAE is not, and why predicting counts with MSE
is a smell.

##### Priors are regularizers

MAP estimation adds the log-prior: $\arg\max_w \log p(D \mid w) + \log p(w)$. A Gaussian prior $w \sim \mathcal{N}(0, \tau^2)$ adds $\lVert w\rVert^2 / 2\tau^2$: **L2 regularization**. A Laplace prior adds $\lVert w\rVert_1 / b$: **L1**, whose kink at zero sets weights exactly to zero. A stronger prior (smaller $\tau$) is a larger
regularization coefficient, and with enough data the likelihood dominates any fixed prior.

##### Entropy, cross-entropy and KL

- Entropy $H(p) = -\sum p \log p$: the average surprise, or the bits needed to encode samples from `p`.
- Cross-entropy $H(p, q) = -\sum p \log q$: the cost of encoding samples from `p` with a code built for `q`.
- KL divergence $D_{KL}(p \Vert q) = H(p, q) - H(p) = \sum p \log (p / q) \ge 0$: the extra cost. Zero only when
  $p = q$; **not symmetric**.

Training with cross-entropy against fixed labels minimizes $D_{KL}(p_{\text{data}} \Vert q_{\text{model}})$, because
$H(p_{\text{data}})$ does not depend on the model.

The asymmetry matters when `q` cannot match `p` (say `p` has two modes and `q` is one Gaussian):

```mermaid
flowchart LR
  F["forward KL(p || q): q pays where p has mass and q does not"] --> F2["q spreads to cover every mode (mode-covering)"]
  R["reverse KL(q || p): q pays where it has mass and p does not"] --> R2["q locks onto one mode (mode-seeking)"]
```

Maximum likelihood is forward KL. Variational inference and the KL penalty in RLHF use reverse KL, which is one
reason RL-tuned models are less diverse than their base models.

##### Conjugate updates

With a Beta(`a`, `b`) prior on a coin's probability of heads and `h` heads in `n` flips, the posterior is
Beta(`a + h`, `b + n − h`), with mean $(a + h)/(a + b + n)$. The prior acts as `a + b` pseudo-observations. Laplace
smoothing in Naive Bayes is exactly this with `a = b = 1`, and the same idea gives Bayesian averages for ratings with
few votes.

##### Calibration

A model is **calibrated** if, among the examples where it says 0.8, 80% are positive. Accuracy says nothing about this:
modern deep networks are often accurate and overconfident. Measure it with a **reliability diagram** and the
**expected calibration error**: bin the predictions by confidence, and average the gap between confidence and
accuracy weighted by the share of examples in each bin.

$$\text{ECE} = \sum_b \frac{n_b}{N}\,\big|\text{acc}(b) - \text{conf}(b)\big|$$

**Temperature scaling** fixes most of it: divide the logits by one scalar `T > 1` fitted on validation data to minimize
the log loss. It does not change any `argmax`, so accuracy is untouched. Label smoothing and mixup during training
also reduce overconfidence; for strongly miscalibrated tabular models, isotonic regression or Platt scaling are the
usual post-hoc fixes.

##### Where to go next
- Bishop, *Pattern Recognition and Machine Learning*, chapters 1 to 3; Murphy, *Probabilistic Machine Learning*.
- *On Calibration of Modern Neural Networks* (Guo et al.) for ECE and temperature scaling.
