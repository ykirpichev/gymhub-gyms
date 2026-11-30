#### Approach

Divide each of the three components by `gpus` once the stage shards it. The test numbers are worth remembering: ZeRO-1
already cuts a 7B model from 112 to 38.5 GB per GPU on eight GPUs, because the optimizer state is three quarters of the
total. Stage 3 makes even a 70B model's state fit easily on 64 GPUs; what then limits you is activations (use
checkpointing) and the all-gather traffic.

#### Choosing a stage

Stage 1 costs no extra communication over plain DP (the reduce-scatter and all-gather replace the all-reduce), so it is
nearly free. Stage 2 is also cheap. Stage 3 adds an all-gather of the weights in the forward and again in the backward
pass: worth it when the model does not otherwise fit, and it overlaps well with compute at large batch.

**Interview focus:** what each stage shards, and the traffic it adds.
