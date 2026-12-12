from random import Random


Message = dict[str, int | bool | str | list[list[int]]]
Outbox = list[tuple[int, Message]]  # (destination node, message)


class Node:
    HEARTBEAT_MS = 50
    BATCH = 64

    def __init__(self, node_id: int, peers: list[int], rng: Random) -> None:
        self.id, self.peers, self.rng = node_id, list(peers), rng
        self.term, self.role, self.voted_for = 0, "follower", None
        self.log, self.commit_index = [], 0
        self.votes = set()
        self.deadline = None
        self.next_heartbeat = 0
        self.next_index, self.match_index = {}, {}

    # -- helpers ---------------------------------------------------------------
    def reset_timer(self, now: int) -> None:
        self.deadline = now + self.rng.randint(150, 300)

    def last_term(self) -> int:
        return self.log[-1][0] if self.log else 0

    def append_for(self, peer: int) -> Message:
        prev = self.next_index[peer]
        return {"type": "append", "term": self.term, "prev_index": prev,
                "prev_term": self.log[prev - 1][0] if prev else 0,
                "entries": self.log[prev:prev + self.BATCH], "commit": self.commit_index}

    def heartbeat(self, now: int) -> Outbox:
        self.next_heartbeat = now + self.HEARTBEAT_MS
        return [(p, self.append_for(p)) for p in self.peers]

    # -- the three entry points ------------------------------------------------
    def tick(self, now: int) -> Outbox:
        if self.deadline is None:
            self.reset_timer(now)
        if self.role == "leader":
            return self.heartbeat(now) if now >= self.next_heartbeat else []
        if now < self.deadline:
            return []
        self.term += 1
        self.role, self.voted_for, self.votes = "candidate", self.id, {self.id}
        self.reset_timer(now)
        msg = {"type": "request_vote", "term": self.term, "last_index": len(self.log), "last_term": self.last_term()}
        return [(p, dict(msg)) for p in self.peers]

    def submit(self, now: int, command: int) -> Outbox:
        if self.role == "leader":
            self.log.append([self.term, command])
        return []

    def receive(self, now: int, src: int, msg: Message) -> Outbox:
        if msg["term"] > self.term:
            self.term, self.role, self.voted_for = msg["term"], "follower", None
        kind = msg["type"]
        if kind == "request_vote":
            up_to_date = (msg["last_term"], msg["last_index"]) >= (self.last_term(), len(self.log))
            granted = msg["term"] == self.term and self.voted_for in (None, src) and up_to_date
            if granted:
                self.voted_for = src
                self.reset_timer(now)
            return [(src, {"type": "vote", "term": self.term, "granted": granted})]
        if kind == "vote":
            if self.role == "candidate" and msg["term"] == self.term and msg["granted"]:
                self.votes.add(src)
                if 2 * len(self.votes) > len(self.peers) + 1:
                    self.role = "leader"
                    self.next_index = {p: len(self.log) for p in self.peers}
                    self.match_index = {p: 0 for p in self.peers}
                    return self.heartbeat(now)
            return []
        if kind == "append":
            if msg["term"] < self.term:
                return [(src, {"type": "append_reply", "term": self.term, "success": False, "match": 0})]
            self.role = "follower"
            self.reset_timer(now)
            prev = msg["prev_index"]
            if prev > len(self.log) or (prev > 0 and self.log[prev - 1][0] != msg["prev_term"]):
                hint = min(prev - 1, len(self.log))
                return [(src, {"type": "append_reply", "term": self.term, "success": False, "match": hint})]
            for k, entry in enumerate(msg["entries"]):
                i = prev + k
                if i < len(self.log) and self.log[i][0] != entry[0]:
                    del self.log[i:]
                if i >= len(self.log):
                    self.log.append(list(entry))
            match = prev + len(msg["entries"])
            if msg["commit"] > self.commit_index:
                self.commit_index = max(self.commit_index, min(msg["commit"], match))
            return [(src, {"type": "append_reply", "term": self.term, "success": True, "match": match})]
        if kind == "append_reply":
            if self.role != "leader" or msg["term"] != self.term:
                return []
            if not msg["success"]:
                self.next_index[src] = max(0, min(self.next_index[src] - 1, msg["match"]))
                return [(src, self.append_for(src))]
            self.match_index[src] = max(self.match_index[src], msg["match"])
            self.next_index[src] = max(self.next_index[src], msg["match"])
            for c in range(len(self.log), self.commit_index, -1):
                if self.log[c - 1][0] != self.term:
                    break
                if 1 + sum(1 for p in self.peers if self.match_index[p] >= c) > (len(self.peers) + 1) // 2:
                    self.commit_index = c
                    break
            if self.next_index[src] < len(self.log):
                return [(src, self.append_for(src))]
            return []
        return []
