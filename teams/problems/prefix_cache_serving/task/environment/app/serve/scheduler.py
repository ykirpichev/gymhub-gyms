"""Scheduler (part: scheduler): who runs this step when the KV cache is full. POLICY.md is the contract.

plan(running, waiting, free_blocks, step, config) -> {"preempt": [ids], "admit": [ids]}
    running: [{"id", "tier", "arrival", "admitted_at", "need", "held"}]
    waiting: [{"id", "tier", "arrival", "need"}]
    config:  {"max_running", "starve_after", "rescue_after"}
    A pure function: it does not change its arguments.
"""


def plan(running, waiting, free_blocks, step, config):
    preempt, admit = [], []
    spare = free_blocks - sum(r["need"] for r in running)
    kept = list(running)
    # Preempt the newest work first: it has the least to lose.
    for victim in sorted(running, key=lambda r: -r["admitted_at"]):
        if spare >= 0:
            break
        kept.remove(victim)
        preempt.append(victim["id"])
        spare += victim["held"] + victim["need"]
    # Interactive first, then oldest first; keep the GPU busy by admitting whatever fits.
    for r in sorted(waiting, key=lambda r: (r["tier"] != "interactive", r["arrival"])):
        if r["need"] <= spare and len(kept) + len(admit) < config["max_running"]:
            admit.append(r["id"])
            spare -= r["need"]
    return {"preempt": preempt, "admit": admit}
