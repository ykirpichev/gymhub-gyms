#### Approach

Three products and two divisions. The useful habit is to carry the GPU-hours next to the days: GPU-hours price the run
(at a few dollars per H100-hour), days decide whether it fits the schedule, and doubling the GPUs halves only the
second.

The tests show the range. A compute-optimal 1B model takes about half a day on one node (84 GPU-hours); an over-trained 8B model at Llama 3's
15T tokens takes over half a million GPU-hours, which is why it is done once and then adapted many times. A 125M model
trains in under six hours on a single A100: small enough to do yourself in the first project below.

**Interview focus:** the formula, MFU realism, and the price of over-training for cheaper inference.
