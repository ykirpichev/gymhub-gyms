# Lesson: what gradient descent actually does

The breadth round asks "why would you use Adam?" or "your loss is NaN after 2,000 steps, what do you check?". Good
answers come from one model of training: a ball rolling on a surface whose curvature changes from one direction to the
next, kicked by noise from mini-batches.

##### Curvature sets the learning rate

Near a minimum, any smooth loss looks like a quadratic $L(w) \approx \tfrac12 (w - w^*)^\top H (w - w^*)$, where $H$
is the Hessian. Along an eigenvector of $H$ with eigenvalue $\lambda$, one gradient step multiplies the distance to the
minimum by $(1 - \eta\lambda)$. So:

- the step converges in that direction only if $|1 - \eta\lambda| < 1$, i.e. $\eta < 2/\lambda$;
- the **largest** curvature $\lambda_{\max}$ sets the stable learning rate, $\eta < 2/\lambda_{\max}$;
- the **smallest** curvature sets the speed: the error in that direction shrinks by $(1 - \eta\lambda_{\min})$ per
  step, so with the best fixed $\eta$ the number of steps grows with the **condition number**
  $\kappa = \lambda_{\max} / \lambda_{\min}$.

```mermaid
flowchart LR
  A["eta below 1/lambda: smooth, monotone"] --> B["1/lambda to 2/lambda: overshoots, oscillates, converges"]
  B --> C["above 2/lambda: oscillation grows, loss explodes"]
```

A long thin valley ($\kappa$ large) is the classic picture: gradient descent zig-zags across the steep walls while
crawling along the flat floor. Feature standardization in linear models, normalization layers and adaptive optimizers
all attack the same problem: they make the curvature more uniform.

##### Momentum

Heavy-ball momentum, `v = μ v + g; w -= η v`, accumulates the consistent direction (the valley floor) and cancels the
alternating one (across the walls). On a quadratic, well-tuned momentum needs about $\sqrt{\kappa}$ times fewer steps
than plain gradient descent instead of $\kappa$. With `μ = 0.9` the effective step in a steady direction is
`η / (1 − μ) = 10 η`, which is why the learning rate is usually lowered when momentum is added.

##### Adaptive methods

Adam divides each coordinate by the running RMS of its gradient, a cheap diagonal estimate of curvature. It helps most
when scales differ wildly between parameters (embeddings that are rarely updated, attention logits, layer norms), which
is why it dominates for transformers. Well-tuned SGD with momentum still matches or beats it on many vision models.

##### Initialization keeps the signal alive

For a layer `y = W x` with `fan_in` inputs and independent weights of variance $\sigma^2$, the output variance is
$\text{fan\_in} \cdot \sigma^2 \cdot \text{Var}(x)$. Stack `L` layers and the factor is raised to the power `L`:
anything other than 1 makes activations (and, symmetrically, gradients) vanish or explode exponentially with depth.

| scheme | weight variance | for |
|---|---|---|
| Xavier / Glorot | ${2 / (\text{fan\_in} + \text{fan\_out})}$ | tanh, linear |
| He / Kaiming | ${2 / \text{fan\_in}}$ | ReLU (it zeros half the signal, hence the 2) |
| scaled residual | output projections scaled by ${1/\sqrt{2L}}$ | deep transformers (GPT-2) |

##### Batch size and gradient noise

A mini-batch gradient is the true gradient plus noise whose variance falls as `1/B`. Up to a point (the **critical
batch size**), doubling `B` and doubling `η` (the **linear scaling rule**) keeps the same trajectory in half the steps;
beyond it, larger batches waste compute. Noise is not only a cost: it helps escape sharp minima, and very large
batches without retuning often generalize worse. Warmup exists largely because early in training the curvature is
high and the optimizer statistics are poor.

##### Reading a loss curve

| symptom | likely cause |
|---|---|
| loss flat from step 0 | learning rate far too small, dead units, a bug that detaches the graph |
| loss NaN or exploding early | learning rate too high, no warmup, a log of 0, fp16 overflow |
| sudden spikes later | too high a learning rate for the current curvature, bad batches, missing gradient clipping |
| training falls, validation rises | overfitting: more data or regularization, early stopping |
| both plateau high | underfitting: a larger model, longer training, a bug in features or labels |
| training loss far below its usual start | label leakage, or a missing shift in sequence models |

##### Where to go next
- Goodfellow, Bengio and Courville, *Deep Learning*, chapter 8 (optimization); *Understanding the difficulty of
  training deep feedforward neural networks* (Glorot and Bengio); *Delving Deep into Rectifiers* (He et al.).
- *An Empirical Model of Large-Batch Training* (McCandlish et al.) for the critical batch size.
