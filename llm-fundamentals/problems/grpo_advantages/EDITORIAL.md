#### Approach

Normalize within each group. The group mean replaces PPO's learned value baseline: it is an unbiased estimate of the
expected reward for this prompt, computed from the samples themselves, so no critic is needed.

#### What the numbers say

A group that is all right or all wrong gives zero advantages and contributes no gradient: those prompts are wasted
compute, which is why practical recipes filter them and keep prompts with a success rate strictly between 0 and 1.
One success among eight gets an advantage of about 2.6 while each failure gets about −0.38: rare successes are
strongly reinforced. Dividing by the standard deviation also up-weights easy and hard prompts (low variance) relative to
medium ones, a bias that Dr. GRPO removes by dropping the division.

**Interview focus:** why there is no critic, and what uniform groups do.
