# Lesson: the losses of post-training

The post-training track named the methods. This one writes them as the losses you would code and the failure modes
you would debug. Every method below optimizes the same idea: make good responses more likely than bad ones, without
drifting too far from the model you started with.

##### Supervised fine-tuning

SFT is next-token cross-entropy on demonstrations, with the **prompt tokens masked out** of the loss (they are inputs,
not targets), and usually several conversations packed into one sequence with attention masks between them. Its
limit: it imitates the demonstrations, including their mistakes, and it cannot learn from "this answer is better than
that one".

##### Reward models and Bradley-Terry

Humans compare two responses more reliably than they score one. The Bradley-Terry model turns a scalar reward into a
preference probability, $P(a \succ b) = \sigma(r(a) - r(b))$, and the reward model is trained on preference pairs with
the loss $-\log \sigma(r_{\text{chosen}} - r_{\text{rejected}})$. Only differences matter, so the reward's offset is
arbitrary and is normalized before RL.

##### PPO with a KL penalty

RLHF maximizes the reward while staying close to the reference (SFT) model:

$$\max_\pi\; \mathbb{E}\big[r(x, y)\big] - \beta\, D_{KL}\big(\pi(\cdot \mid x) \,\Vert\, \pi_{\text{ref}}(\cdot \mid x)\big)$$

PPO optimizes it with the **clipped surrogate**: with the probability ratio $\rho = \pi_\theta(a) / \pi_{\text{old}}(a)$
of each token and an advantage $A$,

$$L = \mathbb{E}\big[\min(\rho A,\; \operatorname{clip}(\rho, 1 - \epsilon, 1 + \epsilon) A)\big]$$

The `min` removes the incentive to move a token's probability further once the ratio has left $[1 - \epsilon,\ 1 + \epsilon]$ in the direction the advantage favours, so a batch of samples can be reused for several gradient steps
safely. The advantage comes from a learned **value model** (critic) with GAE: a second network as large as the
policy, which is most of PPO's cost and complexity.

##### DPO: the same objective, no RL loop

The KL-regularized objective has a closed-form optimum, $\pi^*(y) \propto \pi_{\text{ref}}(y) e^{r(y)/\beta}$, which
gives an implicit reward $\beta \log(\pi / \pi_{\text{ref}})$. Substituting it into the Bradley-Terry loss gives DPO:

$$L_{\text{DPO}} = -\log \sigma\Big(\beta\big[(\log \pi(y_w) - \log \pi_{\text{ref}}(y_w)) - (\log \pi(y_l) - \log \pi_{\text{ref}}(y_l))\big]\Big)$$

One supervised loss on preference pairs: no reward model, no sampling, no critic. It is offline (it learns only from the
pairs it is given), and it can lower the probability of both responses as long as the rejected one falls faster.

##### GRPO and verifiable rewards

GRPO drops the critic: for each prompt, sample a **group** of `G` responses, score them, and use the group-normalized
reward as every token's advantage,

$$A_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r) + \epsilon}$$

then apply PPO's clipped objective with a KL term to the reference. A group where all responses get the same reward
gives zero advantage and teaches nothing, so prompts that are always or never solved are filtered out (DAPO's dynamic
sampling). With **verifiable rewards** (RLVR: a math answer checker, unit tests for code) there is no reward model to
exploit, and this recipe produced the reasoning models of 2025.

##### Reward hacking

A policy optimized against a proxy finds the proxy's flaws: longer answers when the reward model likes length, flattery,
hedging, tests that are special-cased instead of passed, an answer format that fools the checker. Defences: the KL
penalty, reward-model ensembles and regular refreshes with new comparisons, length-controlled evaluation, held-out
checks of the behaviour you actually want, and verifiers that are hard to game.

##### Best-of-n, distillation and test-time compute

- **Rejection sampling / best-of-n:** sample `n` responses, keep the best by a reward model or verifier, and fine-tune
  on them (or just serve the best). With a perfect verifier and per-sample success `p`, the chance that at least one of
  `n` is right is ${1 - (1 - p)^n}$.
- **Distillation:** train a small model on a large model's outputs (or its full token distributions). Most small
  reasoning models are distilled rather than trained with RL directly.
- **Test-time compute:** longer chains of thought, several samples with majority voting (self-consistency), or search
  against a verifier trade inference FLOPs for accuracy, and reasoning models learned with RLVR to use it themselves.

##### Where to go next
- *Training language models to follow instructions with human feedback* (Ouyang et al.); *Proximal Policy Optimization
  Algorithms* (Schulman et al.); *Direct Preference Optimization* (Rafailov et al.); *DeepSeekMath* (GRPO) and
  *DeepSeek-R1*; *DAPO* (Yu et al.).
- The ML coding gym's DPO-loss exercise.
