from random import Random
from typing import Literal, TypedDict


class Header(TypedDict):
    type: Literal["request_vote", "vote", "append", "append_reply"]
    term: int


class Message(Header, total=False):
    granted: bool


Outbox = list[tuple[int, Message]]  # (destination node, message)


class Node:
    def __init__(self, node_id: int, peers: list[int], rng: Random) -> None:
        self.id, self.peers, self.rng = node_id, list(peers), rng
        self.term, self.role = 0, "follower"
        self.votes: set[int] = set()
        self.deadline = 150

    def tick(self, now: int) -> Outbox:
        if self.role == "leader":
            return [(p, {"type": "append", "term": self.term}) for p in self.peers]
        if now < self.deadline:
            return []
        self.term += 1
        self.role, self.votes = "candidate", {self.id}
        self.deadline = now + 150
        return [(p, {"type": "request_vote", "term": self.term}) for p in self.peers]

    def receive(self, now: int, src: int, msg: Message) -> Outbox:
        kind = msg["type"]
        if kind == "request_vote":
            granted = msg["term"] >= self.term
            if granted:
                self.term, self.role = msg["term"], "follower"
                self.deadline = now + 150
            return [(src, {"type": "vote", "term": self.term, "granted": granted})]
        if kind == "vote":
            if self.role == "candidate" and msg["term"] == self.term and msg["granted"]:
                self.votes.add(src)
                if 2 * len(self.votes) > len(self.peers) + 1:
                    self.role = "leader"
            return []
        if kind == "append":
            if msg["term"] >= self.term and self.role != "leader":
                self.term, self.role = msg["term"], "follower"
                self.deadline = now + 150
            return [(src, {"type": "append_reply", "term": self.term})]
        return []
