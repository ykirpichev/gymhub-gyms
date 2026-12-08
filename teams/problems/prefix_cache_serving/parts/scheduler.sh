#!/bin/bash
# Part "scheduler": POLICY.md: victim order, front/back queues with promotion, no skipping, interactive rescue.
set -e
cat > /app/serve/scheduler.py <<'PY'
"""Scheduler (part: scheduler): who runs this step when the KV cache is full. POLICY.md is the contract.

plan(running, waiting, free_blocks, step, config) -> {"preempt": [ids], "admit": [ids]}
    running: [{"id", "tier", "arrival", "admitted_at", "need", "held"}]
    waiting: [{"id", "tier", "arrival", "need"}]
    config:  {"max_running", "starve_after", "rescue_after"}
    A pure function: it does not change its arguments.
"""


def _victim_order(requests):
    return sorted(requests, key=lambda r: (r["tier"] == "batch", r["admitted_at"], r["id"]), reverse=True)


def plan(running, waiting, free_blocks, step, config):
    preempt, admit = [], []
    kept = list(running)
    spare = free_blocks - sum(r["need"] for r in kept)
    for victim in _victim_order(running):
        if spare >= 0:
            break
        kept.remove(victim)
        preempt.append(victim["id"])
        spare += victim["held"] + victim["need"]

    def promoted(r):
        return r["tier"] == "batch" and step - r["arrival"] >= config["starve_after"]

    front = sorted((r for r in waiting if r["tier"] != "batch" or promoted(r)), key=lambda r: (r["arrival"], r["id"]))
    back = sorted((r for r in waiting if r["tier"] == "batch" and not promoted(r)), key=lambda r: (r["arrival"], r["id"]))
    stopped = None
    for r in front + back:
        if r["need"] <= spare and len(kept) + len(admit) < config["max_running"]:
            admit.append(r["id"])
            spare -= r["need"]
        else:
            stopped = r
            break
    if stopped is not None and stopped["tier"] == "interactive" and step - stopped["arrival"] >= config["rescue_after"]:
        batch = [r for r in _victim_order(kept) if r["tier"] == "batch"]
        slots = config["max_running"] - len(kept) - len(admit)

        def fits(sp, sl):
            return stopped["need"] <= sp and sl >= 1

        if fits(spare + sum(r["held"] + r["need"] for r in batch), slots + len(batch)):
            for victim in batch:
                if fits(spare, slots):
                    break
                preempt.append(victim["id"])
                spare += victim["held"] + victim["need"]
                slots += 1
            admit.append(stopped["id"])
    return {"preempt": preempt, "admit": admit}
PY
