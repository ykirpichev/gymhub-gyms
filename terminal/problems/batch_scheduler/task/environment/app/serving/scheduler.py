"""Continuous batching: which requests run in the next forward pass."""


class Scheduler:
    def __init__(self, total_blocks, block_size, max_batch_tokens, max_running):
        self.total_blocks, self.block_size = total_blocks, block_size
        self.max_batch_tokens, self.max_running = max_batch_tokens, max_running
        self.waiting = []
        self.running = []
        self.reqs = {}
        self.used = 0

    def add(self, req_id, prompt_len, max_new_tokens):
        if req_id in self.reqs:
            raise ValueError(f"duplicate request {req_id}")
        self.reqs[req_id] = {"prompt": prompt_len, "max_new": max_new_tokens, "generated": 0, "blocks": 0}
        self.waiting.append(req_id)

    def _blocks(self, tokens):
        return tokens // self.block_size

    def step(self):
        plan = {"decode": [], "prefill": [], "preempted": [], "finished": []}
        budget = self.max_batch_tokens
        for rid in list(self.running):
            r = self.reqs[rid]
            need = self._blocks(r["prompt"] + r["generated"] + 1) - r["blocks"]
            if need > self.total_blocks - self.used:
                victim = self.running.pop(0)
                self.used -= self.reqs[victim]["blocks"]
                self.reqs[victim].update(blocks=0, generated=0)
                self.waiting.append(victim)
                plan["preempted"].append(victim)
                if victim == rid:
                    continue
            r["blocks"] += need
            self.used += need
            budget -= 1
            plan["decode"].append(rid)
        # shortest prompts first: more requests per step
        for rid in sorted(self.waiting, key=lambda rid: self.reqs[rid]["prompt"]):
            if len(self.running) >= self.max_running:
                break
            r = self.reqs[rid]
            need = self._blocks(r["prompt"] + 1)
            if r["prompt"] <= budget and need <= self.total_blocks - self.used:
                self.waiting.remove(rid)
                r["blocks"] = need
                self.used += need
                budget -= r["prompt"]
                self.running.append(rid)
                plan["prefill"].append(rid)
        for rid in plan["decode"] + plan["prefill"]:
            self.reqs[rid]["generated"] += 1
        for rid in list(self.running):
            r = self.reqs[rid]
            if r["generated"] >= r["max_new"]:
                self.running.remove(rid)
                self.used -= r["blocks"]
                plan["finished"].append(rid)
        return plan
