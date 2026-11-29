def solve(n_params, bytes_per_param, kv_bytes_per_token, batch, context, bandwidth, peak):
    mem = (n_params * bytes_per_param + batch * context * kv_bytes_per_token) / bandwidth
    comp = 2 * n_params * batch / peak
    return [max(mem, comp) * 1000, "memory" if mem >= comp else "compute"]
