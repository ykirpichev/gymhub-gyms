def solve(a, b, diag):
    lo = max(0, diag - len(b))
    hi = min(diag, len(a))
    while lo < hi:
        mid = (lo + hi) // 2
        if a[mid] <= b[diag - mid - 1]:
            lo = mid + 1
        else:
            hi = mid
    return [lo, diag - lo]
