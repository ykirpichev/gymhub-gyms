# Lesson: trees that learn from their mistakes

On tabular data (rows of mixed numeric and categorical features), gradient-boosted trees remain the model to beat, and
interviews for ranking, ads, fraud and risk teams go deep on them. Two ideas carry the whole topic: boosting reduces
**bias** by adding trees that fix the current errors, and bagging reduces **variance** by averaging trees that make
different errors.

##### Boosting is gradient descent on functions

Start with a constant prediction $F_0$. At round `m`, compute for every example the negative gradient of the loss with
respect to the current prediction, the **pseudo-residual** $r_i = -\partial \ell(y_i, F(x_i)) / \partial F(x_i)$, fit
a small tree to it, and add a shrunken copy: $F_m = F_{m-1} + \nu\, h_m$. For squared error the pseudo-residual is
just $y - F$; for log loss it is $y - p$. The learning rate $\nu$ (0.01 to 0.1) and the number of rounds trade off,
and early stopping on a validation set picks the number of rounds.

```mermaid
flowchart LR
  F0["F0: constant"] --> G1["gradients and hessians of the loss at F"]
  G1 --> T1["fit a tree to them"]
  T1 --> U1["F = F + nu * tree"]
  U1 --> G1
```

##### XGBoost: a second-order step per leaf

XGBoost uses a second-order Taylor expansion of the loss. With $g_i$ and $h_i$ the first and second derivatives at the
current prediction, a leaf holding the examples `I` with $G = \sum_{i \in I} g_i$ and $H = \sum_{i \in I} h_i$ gets
the optimal weight and the objective improvement

$$w^* = -\frac{G}{H + \lambda} \qquad \text{score} = \frac{G^2}{H + \lambda}$$

and splitting a node into left and right children gains

$$\text{gain} = \tfrac12\left(\frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda}\right) - \gamma$$

`λ` shrinks leaf weights (L2 on the leaves), `γ` is the minimum gain to split (pruning), and `min_child_weight` is a
lower bound on `H`. For log loss $h = p(1 - p)$: examples the model is already sure about weigh little.

##### Making it fast

- **Histogram splits** (LightGBM, XGBoost's `hist`): bucket each feature into at most 256 bins once, then evaluate only
  bin boundaries. Split finding becomes linear in the number of bins, and the histogram of one child is the parent's
  minus the other child's.
- **Leaf-wise growth** (LightGBM) expands the leaf with the largest gain instead of a whole level: deeper, more
  accurate trees for the same number of leaves, and more risk of overfitting on small data.
- **Categorical features:** one-hot encoding is wasteful for high cardinality; CatBoost uses ordered target statistics
  (each row's encoding uses only earlier rows) to avoid target leakage.

##### Forests: averaging away variance

The average of `B` trees, each with variance $\sigma^2$ and pairwise correlation $\rho$, has variance

$$\rho\,\sigma^2 + \frac{1 - \rho}{B}\,\sigma^2$$

More trees only shrink the second term; the first is a floor set by how similar the trees are. That is why random
forests also **subsample features** at each split (typically $\sqrt{d}$ for classification): it decorrelates the trees
and lowers the floor. The examples left out of a tree's bootstrap sample (about 37%) give a free **out-of-bag** estimate
of the error.

##### Importance and explanations

- **Impurity importance** (mean decrease in impurity, the default in many libraries) is computed on training data and
  favours high-cardinality features, which offer many split points even when they are noise.
- **Permutation importance** shuffles one feature on validation data and measures the drop in the metric. It is
  model-agnostic, but correlated features share the credit: shuffling one leaves its twin to carry the signal.
- **Shapley values** split one prediction among the features fairly. For a value function $v(S)$ (the model's
  expected output when only the features in `S` are known),
  $$\phi_i = \sum_{S \subseteq N \setminus \{i\}} \frac{|S|!\,(n - |S| - 1)!}{n!}\big(v(S \cup \{i\}) - v(S)\big)$$
  They are the only attribution that is efficient (they sum to `v(N) − v(∅)`), symmetric, and gives zero to a feature
  that never changes `v`. SHAP's TreeSHAP computes them exactly for trees in polynomial time.

None of these is causal: they explain the model, not the world.

##### Where to go next
- *XGBoost: A Scalable Tree Boosting System* (Chen and Guestrin); *LightGBM* (Ke et al.); *Greedy Function
  Approximation: A Gradient Boosting Machine* (Friedman).
- *A Unified Approach to Interpreting Model Predictions* (Lundberg and Lee) for SHAP.
- The ML coding gym's gradient-boosting step and decision-tree split exercises.
