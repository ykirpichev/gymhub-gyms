def solve(M: int, N: int, K: int, BM: int, BN: int, elem_bytes: int) -> tuple[int, float]:
    if M % BM or N % BN:
        raise ValueError("tiles must divide the matrix")
    blocks = (M // BM) * (N // BN)
    bytes_read = blocks * (BM * K + K * BN) * elem_bytes
    flops = 2 * M * N * K
    return (bytes_read, flops / (bytes_read + M * N * elem_bytes))
