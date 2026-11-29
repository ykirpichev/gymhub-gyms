# Memory per GPU under ZeRO

Return the training state per GPU, in GB (10⁹ bytes), for a model of `n_params` parameters trained with mixed-precision
Adam (2 bytes of weights, 2 of gradients and 12 of optimizer state per parameter) on `gpus` data-parallel GPUs with ZeRO
stage `stage`:

- stage 0: nothing sharded;
- stage 1: the optimizer state is divided by `gpus`;
- stage 2: the optimizer state and the gradients are divided by `gpus`;
- stage 3: everything is divided by `gpus`.
