# Lesson: answering a breadth question

The breadth round moves fast: twenty questions in forty-five minutes, from "what is regularization" to "your
validation loss is rising, what do you do". Interviewers grade **depth on demand**: a crisp first answer, then the
next level down when they push. A structure keeps you crisp.

##### Five parts, in order

1. **Definition** in one sentence. "Regularization is any change to learning that trades training fit for
   generalization."
2. **Intuition** or picture. "It keeps the model from bending to fit the noise."
3. **Mechanism or math**, briefly. "L2 adds `λ‖w‖²` to the loss, which is a Gaussian prior; the gradient adds `2λw`,
   so weights decay."
4. **Trade-offs and when to use it.** "L1 for sparsity and feature selection; L2 when features are correlated; dropout
   and data augmentation for networks."
5. **An example from practice**, or the failure that taught you. "On a CTR model, L1 removed 80% of the crossed
   features with no loss in AUC."

Stop after part 2 or 3 and let the interviewer choose where to go. Rambling through all five unprompted reads as
recitation.

##### Decisions come from costs

A classifier outputs a probability; a product needs a decision. If a false negative costs $C_{FN}$ and a false
positive $C_{FP}$, acting is worth it when $p \cdot C_{FN} > (1 - p) \cdot C_{FP}$, so the threshold is

$$p^* = \frac{C_{FP}}{C_{FP} + C_{FN}}$$

which is only meaningful if the probabilities are calibrated. Accuracy at 0.5 is almost never the metric a business
needs.

##### Debugging questions

For "the model does X, what do you do?", name the hypotheses in order of cost to check: data (leakage, label noise,
shift), then the evaluation (split, metric, sample size), then training (learning rate, convergence), then the model
(capacity, regularization). Say what evidence would distinguish them.

The exercises below mix everything from the earlier tracks. The two projects at the end are longer and self-checked.
