def solve(M, N, K, BM, BN, BK, TM, TN):
    blocks = (M // BM) * (N // BN)
    steps = K // BK
    global_loads = blocks * steps * (BM * BK + BK * BN)
    threads = (BM // TM) * (BN // TN)
    shared_loads = blocks * steps * BK * threads * (TM + TN)
    fmas = M * N * K
    return [global_loads, shared_loads, fmas, round(global_loads / fmas, 4), round(shared_loads / fmas, 4)]
