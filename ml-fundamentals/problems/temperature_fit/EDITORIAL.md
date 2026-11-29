#### Approach

A grid over `T` and a stable log-softmax per candidate. In practice you minimize the NLL over `log T` with a few steps
of L-BFGS on the validation logits, but the objective is one-dimensional and smooth, so a grid is a fine answer.

The second test is the typical deep-network case: logits of ±10 make the model 99.995% sure, and one wrong example costs
10 nats. Raising `T` softens every prediction and reduces the total loss. The third test is the opposite: the model is
always right, so sharper is better. Neither changes the predicted classes.

**Interview focus:** why temperature scaling keeps accuracy, and why it is fitted on validation data, not training data.
