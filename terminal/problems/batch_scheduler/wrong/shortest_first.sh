#!/bin/bash
# Wrong: everything right but admission picks the shortest waiting prompt that fits (starvation).
cat > /app/serving/scheduler.py <<'PY'
"""Continuous batching scheduler: the contract in README.md."""
from collections import deque


def blocks_for(tokens, block_size):
    return -(-tokens // block_size)


class Scheduler:
    def __init__(self, total_blocks, block_size, max_batch_tokens, max_running):
        self.total_blocks, self.block_size = total_blocks, block_size
        self.max_batch_tokens, self.max_running = max_batch_tokens, max_running
        self.waiting = deque()          # request ids, front first
        self.running = []               # request ids, oldest admission first
        self.reqs = {}                  # id -> {"prompt", "max_new", "generated", "blocks"}
        self.used = 0

    def add(self, req_id, prompt_len, max_new_tokens):
        if req_id in self.reqs:
            raise ValueError(f"duplicate request {req_id}")
        if prompt_len < 1 or max_new_tokens < 1:
            raise ValueError("prompt_len and max_new_tokens must be at least 1")
        if prompt_len > self.max_batch_tokens or blocks_for(prompt_len + max_new_tokens, self.block_size) > self.total_blocks:
            raise ValueError(f"request {req_id} can never fit")
        self.reqs[req_id] = {"prompt": prompt_len, "max_new": max_new_tokens, "generated": 0, "blocks": 0}
        self.waiting.append(req_id)

    def _free(self, req_id):
        self.used -= self.reqs[req_id]["blocks"]
        self.reqs[req_id]["blocks"] = 0

    def step(self):
        plan = {"decode": [], "prefill": [], "preempted": [], "finished": []}
        budget = self.max_batch_tokens
        # 1. decode: every running request grows by one token, oldest first
        i = 0
        while i < len(self.running):
            rid = self.running[i]
            r = self.reqs[rid]
            need = blocks_for(r["prompt"] + r["generated"] + 1, self.block_size) - r["blocks"]
            while need > self.total_blocks - self.used:
                victim = self.running.pop()          # the newest admission
                self._free(victim)
                self.reqs[victim]["generated"] = 0
                self.waiting.appendleft(victim)
                plan["preempted"].append(victim)
                if victim == rid:
                    break
            if rid not in self.running:
                break
            r["blocks"] += need
            self.used += need
            budget -= 1
            plan["decode"].append(rid)
            i += 1
        # 2. prefill: first come, first served, never past a request that does not fit, none after a preemption
        if not plan["preempted"]:
            while self.waiting and len(self.running) < self.max_running:
                fits = [w for w in sorted(self.waiting, key=lambda w: self.reqs[w]["prompt"]) if self.reqs[w]["prompt"] <= budget and blocks_for(self.reqs[w]["prompt"] + 1, self.block_size) <= self.total_blocks - self.used]
                if not fits:
                    break
                rid = fits[0]
                r = self.reqs[rid]
                need = blocks_for(r["prompt"] + 1, self.block_size)
                if r["prompt"] > budget or need > self.total_blocks - self.used:
                    break
                self.waiting.remove(rid)
                r["blocks"], self.used = need, self.used + need
                budget -= r["prompt"]
                self.running.append(rid)
                plan["prefill"].append(rid)
        # 3. tokens come out
        for rid in plan["decode"] + plan["prefill"]:
            self.reqs[rid]["generated"] += 1
        for rid in list(self.running):
            if self.reqs[rid]["generated"] >= self.reqs[rid]["max_new"]:
                self.running.remove(rid)
                self._free(rid)
                plan["finished"].append(rid)
        return plan
PY
