from random import Random


Message = dict[str, int | bool | str]
Outbox = list[tuple[int, Message]]  # (destination node, message)


class Node:
    HEARTBEAT_MS = 50

    def __init__(self, node_id: int, peers: list[int], rng: Random) -> None:
        self.id, self.peers, self.rng = node_id, list(peers), rng
        self.term, self.role, self.voted_for = 0, "follower", None
        self.votes = set()
        self.deadline = None
        self.next_heartbeat = 0

    def reset_timer(self, now: int) -> None:
        self.deadline = now + self.rng.randint(150, 300)

    def tick(self, now: int) -> Outbox:
        if self.deadline is None:
            self.reset_timer(now)
        if self.role == "leader":
            if now < self.next_heartbeat:
                return []
            self.next_heartbeat = now + self.HEARTBEAT_MS
            return [(p, {"type": "append", "term": self.term}) for p in self.peers]
        if now < self.deadline:
            return []
        self.term += 1
        self.role, self.voted_for, self.votes = "candidate", self.id, {self.id}
        self.reset_timer(now)
        return [(p, {"type": "request_vote", "term": self.term}) for p in self.peers]

    def receive(self, now: int, src: int, msg: Message) -> Outbox:
        if msg["term"] > self.term:
            self.term, self.role, self.voted_for = msg["term"], "follower", None
        kind = msg["type"]
        if kind == "request_vote":
            granted = msg["term"] == self.term and self.voted_for in (None, src)
            if granted:
                self.voted_for = src
                self.reset_timer(now)
            return [(src, {"type": "vote", "term": self.term, "granted": granted})]
        if kind == "vote":
            if self.role == "candidate" and msg["term"] == self.term and msg["granted"]:
                self.votes.add(src)
                if 2 * len(self.votes) > len(self.peers) + 1:
                    self.role = "leader"
                    self.next_heartbeat = now
                    return self.tick(now)
            return []
        if kind == "append":
            if msg["term"] < self.term:
                return [(src, {"type": "append_reply", "term": self.term})]
            self.role = "follower"
            self.reset_timer(now)
            return [(src, {"type": "append_reply", "term": self.term})]
        return []
