"""The serving engine (shared; nobody's part, and the hidden check uses its own copy).

It wires the five parts together: the scheduler decides, the block pool and the prefix cache hold the KV
cache, the draft and target models propose and verify tokens (spec), and each sequence's decoder streams
text. The toy model reads its context back out of the KV blocks, so a block shared or freed by mistake
changes the text. The text of every sequence depends only on the seed, the sequence and the position (not
on scheduling), so a correct engine with a different schedule writes the same text, later or sooner."""
from sim import model, rng
from sim.errors import OutOfBlocks
from sim.vocab import TOKENS, V


class EngineError(Exception):
    pass


class Engine:
    def __init__(self, mods, config, seed):
        self.mods, self.cfg, self.seed = mods, config, seed
        self.B = config["block_size"]
        self.pool = mods("blocks").BlockPool(config["n_blocks"])
        self.cache = mods("prefix").PrefixCache(self.pool, self.B)
        self.kv = {}

    # ---- blocks ----------------------------------------------------------------------------------
    def _alloc(self):
        while True:
            try:
                return self.pool.alloc()
            except OutOfBlocks:
                if not self.cache.evict(1):
                    raise EngineError("out of KV blocks: the scheduler admitted more than fits") from None

    def _writable(self, block):
        while True:
            try:
                return self.pool.writable(block)
            except OutOfBlocks:
                if not self.cache.evict(1):
                    raise EngineError("out of KV blocks: the scheduler admitted more than fits") from None

    def _append(self, seq, token):
        fill = len(seq["tokens"]) % self.B
        if fill == 0:
            block = self._alloc()
            self.kv[block] = [token]
            seq["table"].append(block)
        else:
            last = seq["table"][-1]
            block, copied = self._writable(last)
            self.kv[block] = list(self.kv.get(last, []))[:fill] + [token]
            seq["table"][-1] = block
        seq["tokens"].append(token)

    def _context(self, seq):
        out = []
        for block in seq["table"]:
            out += self.kv.get(block, [])[:self.B]
        return out[:len(seq["tokens"])]

    def _release(self, seq):
        for block in seq["table"]:
            self.pool.release(block)
        seq["table"] = []

    def _prefill(self, seq):
        tokens = seq["tokens"]
        table = list(self.cache.match(tokens))
        if len(table) * self.B >= len(tokens) or len(table) > (len(tokens) - 1) // self.B:
            raise EngineError("the prefix cache matched the whole prompt")
        for start in range(len(table) * self.B, len(tokens), self.B):
            block = self._alloc()
            self.kv[block] = list(tokens[start:start + self.B])
            table.append(block)
        seq["table"] = table
        self.cache.insert(tokens, table)

    # ---- scheduling inputs ------------------------------------------------------------------------
    def _need_running(self, group):
        need = 0
        for seq in group["seqs"]:
            if seq["done"]:
                continue
            t = min(self.cfg["draft_k"] + 1, seq["max_new"] - seq["gen"])
            fill = len(seq["tokens"]) % self.B
            if fill == 0:
                need += -(-t // self.B)
            else:
                need += -(-(fill + t) // self.B) - 1 + (1 if self.pool.refcount(seq["table"][-1]) > 1 else 0)
        return need

    def _held(self, group):
        refs = {}
        for seq in group["seqs"]:
            for block in seq["table"]:
                refs[block] = refs.get(block, 0) + 1
        return sum(1 for block, n in refs.items() if self.pool.refcount(block) == n)

    def _need_waiting(self, group):
        live = [s for s in group["seqs"] if not s["done"]]
        if len({tuple(s["tokens"]) for s in live}) == 1:
            return -(-len(live[0]["tokens"]) // self.B)
        return sum(-(-len(s["tokens"]) // self.B) for s in live)

    # ---- decoding -----------------------------------------------------------------------------------
    def _decode(self, seq):
        spec = self.mods("spec")
        ctx = self._context(seq)
        pos = len(seq["tokens"])
        k = max(0, min(self.cfg["draft_k"], seq["max_new"] - seq["gen"] - 1))
        draft, q_rows, c = [], [], list(ctx)
        for j in range(k):
            q = model.draft(c)
            x = model.sample(q, rng.uniform(self.seed, seq["key"], pos, "d", j))
            draft.append(x)
            q_rows.append(q)
            c.append(x)
        p_rows = [model.target(ctx + draft[:j]) for j in range(k + 1)]
        uniforms = [rng.uniform(self.seed, seq["key"], pos, "v", j) for j in range(k + 1)]
        out = spec.verify(list(draft), [list(r) for r in q_rows], [list(r) for r in p_rows], list(uniforms))
        if not isinstance(out, list) or not 1 <= len(out) <= k + 1 or not all(isinstance(x, int) and 0 <= x < V for x in out):
            raise EngineError(f"spec.verify returned {out!r:.60}")
        for x in out:
            self._append(seq, x)
            seq["gen"] += 1
            seq["text"] += seq["decoder"].push(TOKENS[x])
            if seq["decoder"].stopped:
                break
        if not seq["decoder"].stopped and seq["gen"] >= seq["max_new"]:
            seq["text"] += seq["decoder"].flush()
        if seq["decoder"].stopped or seq["gen"] >= seq["max_new"]:
            seq["done"] = True
            self._release(seq)

    # ---- the loop -----------------------------------------------------------------------------------
    def run(self, requests, max_steps=3000):
        stream, scheduler = self.mods("stream"), self.mods("scheduler")
        groups = []
        for r in requests:
            seqs = [{"key": f"{r['id']}.{j}", "tokens": list(r["prompt"]), "gen": 0, "max_new": r["max_new"],
                     "table": [], "text": "", "done": False, "decoder": stream.Decoder(list(r["stops"]))}
                    for j in range(r["n"])]
            groups.append({"id": r["id"], "tier": r["tier"], "arrival": r["arrival"], "seqs": seqs,
                           "state": "new", "admitted_at": None, "preempted": 0, "finished": None, "requeue": False})
        running = []
        cfg = {k: self.cfg[k] for k in ("max_running", "starve_after", "rescue_after")}
        for step in range(max_steps):
            if all(g["state"] == "finished" for g in groups):
                break
            waiting = [g for g in groups if g["state"] in ("new", "waiting") and g["arrival"] <= step and not g["requeue"]]
            for g in groups:
                g["requeue"] = False
            r_view = [{"id": g["id"], "tier": g["tier"], "arrival": g["arrival"], "admitted_at": g["admitted_at"],
                       "need": self._need_running(g), "held": self._held(g)} for g in running]
            w_view = [{"id": g["id"], "tier": g["tier"], "arrival": g["arrival"], "need": self._need_waiting(g)} for g in waiting]
            free = self.pool.free_count() + self.cache.evictable()
            decision = scheduler.plan([dict(r) for r in r_view], [dict(w) for w in w_view], free, step, dict(cfg))
            preempt, admit = list(decision.get("preempt") or []), list(decision.get("admit") or [])
            by_id = {g["id"]: g for g in groups}
            if len(set(preempt)) != len(preempt) or any(by_id.get(i) not in running for i in preempt):
                raise EngineError(f"step {step}: preempt names a request that is not running: {preempt}")
            if len(set(admit)) != len(admit) or any(by_id.get(i) not in waiting for i in admit):
                raise EngineError(f"step {step}: admit names a request that is not waiting: {admit}")
            for rid in preempt:
                g = by_id[rid]
                for seq in g["seqs"]:
                    if not seq["done"]:
                        self._release(seq)
                running.remove(g)
                g.update(state="waiting", preempted=g["preempted"] + 1, requeue=True)
            kept = list(running)
            for rid in admit:
                g = by_id[rid]
                live = [s for s in g["seqs"] if not s["done"]]
                if len({tuple(s["tokens"]) for s in live}) == 1:
                    self._prefill(live[0])
                    for other in live[1:]:
                        for block in live[0]["table"]:
                            self.pool.ref(block)
                        other["table"] = list(live[0]["table"])
                else:
                    for seq in live:
                        self._prefill(seq)
                g.update(state="running", admitted_at=step)
                running.append(g)
            if len(running) > self.cfg["max_running"]:
                raise EngineError(f"step {step}: {len(running)} running, max_running is {self.cfg['max_running']}")
            for g in kept:
                for seq in g["seqs"]:
                    if not seq["done"]:
                        self._decode(seq)
                if all(s["done"] for s in g["seqs"]):
                    g.update(state="finished", finished=step)
                    running.remove(g)
        else:
            raise EngineError(f"not finished after {max_steps} steps")
        return {
            "requests": [{"id": g["id"], "texts": [s["text"] for s in g["seqs"]], "finished": g["finished"],
                          "preempted": g["preempted"]} for g in groups],
            "steps": step,
            "free_blocks": self.pool.free_count(),
            "cached_blocks": len(self.cache),
            "cache_only": self.cache.evictable(),
        }
