#!/bin/bash
# Part "spec": integer acceptance test, residual resampling, bonus token when every draft is accepted.
set -e
cat > /app/serve/spec.py <<'PY'
"""Speculative decoding (part: spec): accept or reject the draft model's tokens so that the output is
distributed exactly as if the target model had sampled every token itself.

Weights are lists of non-negative ints over the vocabulary (not normalised): p = target, q = draft,
P = sum(p), Q = sum(q); the probability of token x is p[x] / P. A uniform u is a pair (num, den) meaning
num / den, with 0 <= num < den.

sample(weights, u) -> int
    Inverse CDF: the smallest token y with (weights[0] + ... + weights[y]) * den > num * sum(weights).

verify(draft, q_rows, p_rows, uniforms) -> list[int]
    draft: the k tokens the draft model proposed (k >= 0); q_rows[i]: the draft weights draft[i] was
    sampled from; p_rows: k + 1 rows of target weights, p_rows[i] for position i (p_rows[k] is the
    position after the last draft token); uniforms: k + 1 uniforms.
    For i = 0 .. k-1, with x = draft[i], p = p_rows[i], q = q_rows[i]: accept x when
        uniforms[i] < (p[x] / P) / (q[x] / Q)       i.e.  num * q[x] * P < den * p[x] * Q
    (a token the draft gave weight 0 is rejected). At the first rejection, at position i, sample the
    replacement from the residual r[y] = max(0, p[y] * Q - q[y] * P) with uniforms[k]; if every r[y] is 0,
    sample from p_rows[i] instead. Return draft[:i] + [replacement].
    If all k are accepted, sample one bonus token from p_rows[k] with uniforms[k] and return draft + [bonus].
    Exact integer arithmetic only: no floats.
"""


def sample(weights, u):
    num, den = u
    total = sum(weights)
    acc = 0
    for token, w in enumerate(weights):
        acc += w
        if acc * den > num * total:
            return token
    raise ValueError("u must be below 1 and the weights not all 0")


def verify(draft, q_rows, p_rows, uniforms):
    k = len(draft)
    for i, x in enumerate(draft):
        p, q = p_rows[i], q_rows[i]
        P, Q = sum(p), sum(q)
        num, den = uniforms[i]
        if q[x] > 0 and num * q[x] * P < den * p[x] * Q:
            continue
        residual = [max(0, p[y] * Q - q[y] * P) for y in range(len(p))]
        return list(draft[:i]) + [sample(residual if any(residual) else p, uniforms[k])]
    return list(draft) + [sample(p_rows[k], uniforms[k])]
PY
