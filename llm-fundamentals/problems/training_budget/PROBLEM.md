# A training budget

Plan a pretraining run. `n_params` parameters are trained on `tokens_per_param · n_params` tokens with `C = 6 N D`
FLOPs, on `gpus` GPUs of `peak` FLOP/s each at utilization `mfu`. Return `[tokens, flops, days, gpu_hours]`.
