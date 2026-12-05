def solve(free):
    n = len(free)
    left, stack = [0] * n, []
    for i in range(n):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        left[i] = stack[-1] + 1 if stack else 0
        stack.append(i)
    best, stack = None, []
    for i in range(n - 1, -1, -1):
        while stack and free[stack[-1]] >= free[i]:
            stack.pop()
        right = stack[-1] - 1 if stack else n - 1
        stack.append(i)
        k = right - left[i] + 1
        cand = (-free[i] * k, k, left[i])
        if best is None or cand < best:
            best = cand
    if best[0] == 0:
        return [0, 0, 1]
    return [-best[0], best[2], best[1]]
