The average prediction alone is biased toward the old mix, because each probability contains the old base rate. One correction moves it part of the way; iterating reaches the maximum-likelihood mix. The method is due to Saerens, Latinne and Decaestecker (2002).

Correcting the already corrected probabilities is the classic bug: it applies the ratio twice, and the mix runs away to a single class.

The method trusts the model's probabilities. If the model is overconfident, so is the estimate: calibrate first (chapter 7). It also trusts the assumption. If the patients themselves look different, this is covariate shift and the numbers mean nothing.
