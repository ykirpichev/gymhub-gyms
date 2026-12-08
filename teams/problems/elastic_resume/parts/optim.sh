#!/bin/bash
# Part "optim": warm-up from (step + 1), integer clip with isqrt, momentum before the update, no mutation.
set -e
cat > /app/ckpt/optim.py <<'PY'
"""Optimizer (part: optim): the learning-rate schedule, gradient clipping and the update, in fixed point
(1.0 = 65536 for weights and gradients; learning rates are integers over cfg["lr_den"]). Use integer
arithmetic exactly as written: // is floor division, as Python's.

lr_at(step, cfg) -> int
    `step` is how many updates were already made (0 for the first). cfg: {"peak", "min", "warmup", "total_steps"}.
    Warm-up: for step < warmup, peak * (step + 1) // warmup. After it, linear decay:
    max(min, peak - (peak - min) * (step - warmup) // max(1, total_steps - warmup)); from total_steps on, min.
clip_scale(norm_sq, max_norm_sq) -> int
    The factor (65536 = 1.0) that brings the gradient's squared norm down to at most max_norm_sq:
    65536 when norm_sq <= max_norm_sq, else isqrt(max_norm_sq * 65536 * 65536 // norm_sq).
step(params, moms, grads, mask, lr, cfg) -> (new_params, new_moms)
    Momentum SGD with decoupled weight decay, element by element; cfg: {"beta": [num, den], "wd": [num, den], "lr_den"}:
        m = moms[i] * beta_num // beta_den + grads[i]
        p = params[i] - lr * m // lr_den - (params[i] * wd_num // wd_den if mask[i] else 0)
    Returns new lists; the arguments are not changed.
"""
from math import isqrt


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["peak"] * (step + 1) // cfg["warmup"]
    if step >= cfg["total_steps"]:
        return cfg["min"]
    span = max(1, cfg["total_steps"] - cfg["warmup"])
    return max(cfg["min"], cfg["peak"] - (cfg["peak"] - cfg["min"]) * (step - cfg["warmup"]) // span)


def clip_scale(norm_sq, max_norm_sq):
    if norm_sq <= max_norm_sq:
        return 65536
    return isqrt(max_norm_sq * 65536 * 65536 // norm_sq)


def step(params, moms, grads, mask, lr, cfg):
    bn, bd = cfg["beta"]
    wn, wd = cfg["wd"]
    new_p, new_m = [], []
    for p, m0, g, decays in zip(params, moms, grads, mask):
        m = m0 * bn // bd + g
        new_m.append(m)
        new_p.append(p - lr * m // cfg["lr_den"] - (p * wn // wd if decays else 0))
    return new_p, new_m
PY
