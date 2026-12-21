# Fix the reversed training step

**Token classifier, part 3.** Repair the starter. The grader provides a trainable scalar `bias` in float64, a list of 2-D int64 target tensors and an SGD optimizer connected to that parameter. Each real label is 0 or 1. Padding is `-100`. All tokens have logits `[0, bias]`.

Clear stale gradients. Backpropagate once for each microbatch with real tokens. Leave the total gradient on the bias and perform **one** optimizer step for the mean loss over all real tokens. Return `None`. If no token is valid, clear gradients and skip the step. Do not concatenate all examples.

Start with `bias = log(7/3)` and a learning rate of 0.1. The [project data](#/gym/pytorch-numpy/token_project) yields 7, 5 and 8 valid tokens. The correct bias after one step is approximately `0.852298`. Does your result change if you move the batch boundaries?
