def solve(n_params, tokens_per_param, gpus, peak, mfu):
    tokens = n_params * tokens_per_param
    flops = 6 * n_params * tokens
    seconds = flops / (gpus * peak * mfu)
    return [tokens, flops, seconds / 86400, seconds * gpus / 3600]
