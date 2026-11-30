# Lesson: experiments beyond the textbook A/B test

The "Evaluation, experiments and monitoring" track covered sample sizes, sample ratio mismatch and peeking. At a
company running thousands of experiments a year, the questions get harder: "the effect we care about is 0.2%, how do
we detect it without a month of traffic?", "click-through rate is a ratio, why is our t-test wrong?", "our ranker
change is too small for an A/B test to see", "drivers are shared between treatment and control".

##### Variance reduction with CUPED

Most of the variance in a metric is between users: heavy users are heavy before and after the change. CUPED (Deng et
al., 2013) subtracts the part of the metric predicted by a **pre-experiment covariate** $X$ (usually the same metric
in the weeks before):

$$Y_{\text{cuped}} = Y - \theta\,(X - \bar{X}), \qquad \theta = \frac{\text{cov}(X, Y)}{\text{var}(X)}$$

Because $X$ was measured before assignment, it is independent of treatment, so the estimated effect stays unbiased,
and the variance shrinks by a factor ${1 - \rho^2}$ where $\rho$ is the correlation between $X$ and $Y$. With
$\rho = 0.7$ the variance halves, which halves the users (or the days) needed. New users have no $X$; give them the
mean.

##### Ratio metrics and the delta method

Click-through rate per experiment arm is $\sum \text{clicks} / \sum \text{views}$, but randomisation is by **user**,
not by view. Views of one user are correlated, so treating every view as independent understates the variance and
produces false positives. The **delta method** linearises the ratio of two user-level means:

$$\text{Var}\!\left(\frac{\bar{C}}{\bar{V}}\right) \approx \frac{1}{n}\left(\frac{\sigma_C^2}{\mu_V^2} - \frac{2\mu_C\,\sigma_{CV}}{\mu_V^3} + \frac{\mu_C^2\,\sigma_V^2}{\mu_V^4}\right)$$

The general rule: the unit of analysis must match the unit of randomisation, or the variance must be computed with
the method above (or a bootstrap over users).

##### Interleaving for rankers

An A/B test of two rankers needs a lot of traffic because each user sees only one. **Interleaving** shows each user
one list merged from both rankers and credits clicks to the ranker that contributed the clicked result. Team-draft
interleaving merges like picking teams in a playground: whoever has fewer picks goes next, a coin decides ties, and
each picks its best result not yet taken. Interleaving detects ranking differences with 10 to 100 times fewer users
than an A/B test; it says which ranker users prefer, not by how much a business metric moves, so it is a fast filter
before the A/B test.

```mermaid
flowchart LR
  A["ranker A: a1 a2 a3"] --> M["team draft"]
  B["ranker B: b1 b2 b3"] --> M
  M --> L["merged list shown to the user, each slot tagged A or B"]
  L --> C["clicks credited to the team that placed the result"]
```

##### Many metrics, many experiments

Fifty metrics at $\alpha = 0.05$ produce two or three "significant" results by chance in every experiment. Options:
declare **one primary metric** in advance, treat the rest as guardrails or exploration, and control the **false
discovery rate** with Benjamini–Hochberg when you do scan many hypotheses (Bonferroni controls the chance of any false
positive and is very conservative). Looking at results every day and stopping when $p < 0.05$ inflates false positives
too; **sequential tests** (always-valid p-values, group-sequential boundaries) let you look as often as you like.

##### Effects that change over time

- **Novelty** (users click a new thing because it is new) and **primacy** (users resist change at first) make week-one
  effects misleading. Plot the effect by day, and by days since a user's first exposure.
- **Long-term holdouts** keep a small group on the old system for months to measure cumulative effects of many
  launches, and effects on retention that a two-week test cannot see.

##### When users interfere

A/B testing assumes one user's treatment does not affect another (SUTVA). Marketplaces and social products break it:
a pricing change for treatment riders takes drivers away from control riders; a feed change for treatment users
changes what control users are sent. Designs that restore independence randomise at a coarser level:

| design | randomises | used for |
|---|---|---|
| cluster randomisation | groups of connected users, cities or markets | social features, local marketplaces |
| switchback | time slices of a whole market, alternating treatment and control | ride-hailing pricing, delivery dispatch |
| two-sided or budget-split | both sides of the market, or split ad budgets | ads marketplaces |

Coarser units mean fewer independent units and wider confidence intervals, which variance reduction then has to win
back.

##### Where to go next
- Deng, Xu, Kohavi, Walker, *Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data* (WSDM 2013).
- Deng, Knoblich, Lu, *Applying the Delta Method in Metric Analytics* (KDD 2018).
- Radlinski, Kurup, Joachims, *How Does Clickthrough Data Reflect Retrieval Quality?* (CIKM 2008), for team-draft interleaving.
- Bojinov, Simchi-Levi, Zhao, *Design and Analysis of Switchback Experiments* (2020).
