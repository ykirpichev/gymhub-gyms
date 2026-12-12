#### The idea
Simulate exactly what the hardware does: every rank sends at once, so compute all messages from the current
state, then deliver them. The chunk a rank sends in reduce-scatter step `s` is the one it received (and added
to) in step `s − 1`, so partial sums travel around the ring, picking up one more contribution per hop. After
`p − 1` hops a chunk has visited every rank.

#### A solution
```python
def solve(data: list[list[float]], steps: int) -> list[list[float]]:
    p = len(data)
    buf = [[float(v) for v in row] for row in data]
    if p == 0:
        return buf
    c = len(buf[0]) // p
    for s in range(steps):
        sends = []
        for r in range(p):
            k = (r - s) % p if s < p - 1 else (r + 1 - (s - (p - 1))) % p
            sends.append(((r + 1) % p, k, buf[r][k * c:(k + 1) * c]))
        for dst, k, values in sends:
            for j, v in enumerate(values):
                if s < p - 1:
                    buf[dst][k * c + j] += v
                else:
                    buf[dst][k * c + j] = v
    return buf
```

#### Checking the indices
In reduce-scatter step `s = p − 2`, rank `r` sends chunk `(r + 2) mod p` to rank `r + 1`, completing it there: so
rank `q` ends up owning chunk `(q + 1) mod p`. In the first all-gather step, rank `r` sends exactly that chunk,
`(r + 1) mod p`, and each later step forwards what arrived in the step before.

#### Pitfalls
- Applying each send immediately: a chunk can then travel two hops in one step and be counted twice.
- Using the same chunk formula in both phases: the all-gather starts from the chunk each rank owns.
