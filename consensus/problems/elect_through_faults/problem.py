from gymkit.spec import Problem

import copy
import heapq
import random


class SafetyViolation(Exception):
    pass


class _Cluster:
    """A cluster of nodes on a simulated network, as a deterministic discrete-event simulation (time in ms).

    Every node is ticked every 10 ms. Messages take 2-9 ms, some are lost, and they can arrive out of order. Faults:
    partitions (a message is delivered only if sender and receiver can reach each other both when it is sent and when it
    arrives) and pauses (a paused node is not ticked and loses the messages sent to it, like a stopped VM).
    """

    TICK = 10

    def __init__(self, node_class, seed, n, duration, faults, loss, log=False, client_every=None, client_stop=None):
        self.net = random.Random(seed * 7919 + 1)
        self.n, self.duration, self.loss, self.with_log = n, duration, loss, log
        self.faults = faults
        self.client_every, self.client_stop = client_every, client_stop
        self.nodes = []
        for i in range(n):
            node = node_class(i, [j for j in range(n) if j != i], random.Random(seed * 1000 + i))
            self.nodes.append(node)
        self.events, self.seq = [], 0
        self.groups = None  # list of sets while partitioned
        self.paused = set()
        self.messages = 0
        self.leaders = {}  # term -> node id
        self.granted = {}  # (voter, term) -> candidate
        self.last_term = [0] * n
        self.was_leader = [None] * n  # term in which the node is currently leader
        self.history = []  # (time, node, term, role) whenever a node's (term, role) changes
        self.state = [None] * n
        # log checks
        self.committed = []  # the committed prefix: [term, command]
        self.commit = [0] * n
        self.leader_log = [None] * n  # snapshot of a leader's log, to check that it only appends
        self.sent = []  # (time, command) offered to a leader
        self.next_command = 1

    # -- plumbing -----------------------------------------------------------------------------------------------
    def push(self, t, kind, data):
        self.seq += 1
        heapq.heappush(self.events, (t, self.seq, kind, data))

    def reachable(self, a, b):
        if self.groups is None:
            return True
        return any(a in g and b in g for g in self.groups)

    def leader_now(self):
        best = None
        for i, node in enumerate(self.nodes):
            if i in self.paused or node.role != "leader":
                continue
            if best is None or node.term > self.nodes[best].term:
                best = i
        return best

    def run(self):
        for t in range(0, self.duration + 1, self.TICK):
            self.push(t, "tick", None)
        for f in self.faults:
            self.push(f["start"], "fault_start", f)
            self.push(f["end"], "fault_end", f)
        if self.client_every:
            for t in range(500, self.client_stop, self.client_every):
                self.push(t, "client", None)
        while self.events:
            now, _, kind, data = heapq.heappop(self.events)
            if now > self.duration:
                break
            getattr(self, "on_" + kind)(now, data)
        return self

    # -- events -------------------------------------------------------------------------------------------------
    def on_tick(self, now, _):
        for i, node in enumerate(self.nodes):
            if i in self.paused:
                continue
            out = node.tick(now)
            self.after(now, i, out, "tick")

    def on_deliver(self, now, data):
        src, dst, msg = data
        if dst in self.paused or not self.reachable(src, dst):
            return
        out = self.nodes[dst].receive(now, src, msg)
        self.after(now, dst, out, "receive")

    def on_client(self, now, _):
        if self.client_stop is not None and now >= self.client_stop:
            return
        i = self.leader_now()
        if i is None:
            return
        command = self.next_command
        self.next_command += 1
        self.sent.append((now, command))
        out = self.nodes[i].submit(now, command)
        self.after(now, i, out, "submit")

    def on_fault_start(self, now, f):
        leader = self.leader_now()
        f["leader"] = leader
        f["leader_term"] = None if leader is None else self.nodes[leader].term
        others = [i for i in range(self.n) if i != leader]
        if f["kind"] == "cut_leader":
            cut = {leader} | set(others[:f.get("with", 0)]) if leader is not None else set(others[:1])
            f["cut"] = cut
            self.groups = [cut, set(range(self.n)) - cut]
        elif f["kind"] == "cut_follower":
            follower = [i for i in others][f.get("pick", 0)]
            f["cut"] = {follower}
            self.groups = [{follower}, set(range(self.n)) - {follower}]
        elif f["kind"] == "pause_leader":
            f["cut"] = {leader} if leader is not None else set()
            self.paused |= f["cut"]
        else:
            raise ValueError(f["kind"])

    def on_fault_end(self, now, f):
        if f["kind"] == "pause_leader":
            self.paused -= f["cut"]
        else:
            self.groups = None

    # -- checks -------------------------------------------------------------------------------------------------
    def after(self, now, i, out, where):
        node = self.nodes[i]
        name = type(node).__name__
        if out is None:
            out = []
        if not isinstance(out, (list, tuple)):
            raise TypeError(f"{name}.{where}() must return a list of (peer, message) pairs, got {type(out).__name__}")
        term, role = node.term, node.role
        if not isinstance(term, int) or role not in ("follower", "candidate", "leader"):
            raise TypeError(f"node {i}: term must be an int and role one of follower, candidate, leader "
                            f"(got term={term!r}, role={role!r})")
        if term < self.last_term[i]:
            raise SafetyViolation(f"t={now} ms: node {i}'s term went down from {self.last_term[i]} to {term}")
        self.last_term[i] = term
        if self.state[i] != (term, role):
            self.state[i] = (term, role)
            self.history.append((now, i, term, role))
        if role == "leader":
            other = self.leaders.setdefault(term, i)
            if other != i:
                raise SafetyViolation(f"t={now} ms: two leaders in term {term}: node {other} and node {i}")
        if self.with_log:
            self.check_log(now, i, node)
        for item in out:
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                raise TypeError(f"node {i}: each item returned by {where}() must be a (peer, message) pair, got {item!r}")
            dst, msg = item
            if dst not in node.peers:
                raise ValueError(f"node {i} sent a message to {dst!r}, which is not one of its peers {node.peers}")
            if not isinstance(msg, dict) or not isinstance(msg.get("type"), str) or not isinstance(msg.get("term"), int):
                raise TypeError(f"node {i}: every message must be a dict with a str 'type' and an int 'term', got {msg!r}")
            if msg["type"] == "vote" and msg.get("granted"):
                key = (i, msg["term"])
                prev = self.granted.setdefault(key, dst)
                if prev != dst:
                    raise SafetyViolation(f"t={now} ms: node {i} granted its vote in term {msg['term']} to both node "
                                          f"{prev} and node {dst}")
            self.messages += 1
            if self.net.random() < self.loss:
                continue
            if not self.reachable(i, dst):
                continue
            self.push(now + self.net.randint(2, 9), "deliver", (i, dst, copy.deepcopy(msg)))
        if role == "leader":
            self.was_leader[i] = term
        else:
            self.was_leader[i] = None

    def check_log(self, now, i, node):
        log, commit = node.log, node.commit_index
        if not isinstance(log, list) or not isinstance(commit, int):
            raise TypeError(f"node {i}: log must be a list and commit_index an int")
        if commit < self.commit[i]:
            raise SafetyViolation(f"t={now} ms: node {i}'s commit_index went down from {self.commit[i]} to {commit}")
        if commit > len(log):
            raise SafetyViolation(f"t={now} ms: node {i} has commit_index {commit} but only {len(log)} log entries: "
                                  f"entries it had committed were removed from its log")
        if node.role == "leader" and commit > self.commit[i] and self.was_leader[i] == node.term:
            entry = log[commit - 1]
            if entry[0] != node.term:
                raise SafetyViolation(
                    f"t={now} ms: leader {i} (term {node.term}) advanced commit_index to {commit}, whose entry is from "
                    f"term {entry[0]}. A leader may only commit by counting replicas of an entry from its own term")
        for k in range(commit):
            entry = list(log[k])
            if k < len(self.committed):
                if entry != self.committed[k]:
                    raise SafetyViolation(
                        f"t={now} ms: node {i} has {entry} at index {k + 1}, but {self.committed[k]} was already "
                        f"committed there")
            else:
                self.committed.append(entry)
        self.commit[i] = commit
        if node.role == "leader":
            snap = self.leader_log[i]
            if snap is not None and snap[0] == node.term and self.was_leader[i] == node.term:
                old = snap[1]
                if len(log) < len(old) or [list(e) for e in log[:len(old)]] != old:
                    raise SafetyViolation(f"t={now} ms: leader {i} removed or changed entries in its own log in term "
                                          f"{node.term}; a leader only appends")
            self.leader_log[i] = (node.term, [list(e) for e in log])
        else:
            self.leader_log[i] = None

    # -- metrics ------------------------------------------------------------------------------------------------
    def leader_at(self, t, nodes=None):
        """Nodes that are leaders at time t (from the history)."""
        state = {}
        for when, i, term, role in self.history:
            if when > t:
                break
            state[i] = (term, role)
        return {i: term for i, (term, role) in state.items() if role == "leader" and (nodes is None or i in nodes)}

SCENARIOS = {
    1: {"faults": [{"kind": "cut_leader", "with": 1, "start": 2000, "end": 4000}], "loss": 0.01},
    2: {"faults": [{"kind": "pause_leader", "start": 2000, "end": 3500}], "loss": 0.01},
    3: {"faults": [{"kind": "cut_follower", "start": 2000, "end": 4000}], "loss": 0.01},
    4: {"faults": [{"kind": "cut_leader", "with": 0, "start": 2000, "end": 4000}], "loss": 0.05},
}
TARGETS = {"first_leader_ms": 1000, "failover_ms": 1500, "stepdown_ms": 300, "messages_per_s": 250}


def _run(node_class, seed):
    import copy as _copy
    sc = _copy.deepcopy(SCENARIOS[seed])
    fault = sc["faults"][0]
    duration = fault["end"] + 3000
    sim = _Cluster(node_class, seed, 5, duration, sc["faults"], sc["loss"])
    result = {"safety": None}
    try:
        sim.run()
    except SafetyViolation as e:
        result["safety"] = str(e)
        return result
    hist = sim.history
    first = next((t for t, i, term, role in hist if role == "leader"), None)
    result["first_leader_ms"] = first
    start, end = fault["start"], fault["end"]
    cut = fault.get("cut", set())
    if fault["kind"] in ("cut_leader", "pause_leader") and fault.get("leader") is not None:
        old_term = fault["leader_term"]
        rest = set(range(5)) - cut
        t_new = next((t for t, i, term, role in hist if t >= start and i in rest and role == "leader" and term > old_term),
                     None)
        result["failover_ms"] = None if t_new is None else t_new - start
        old = fault["leader"]
        still = sim.leader_at(end).get(old) == old_term
        if still:
            t_down = next((t for t, i, term, role in hist if t >= end and i == old and (role != "leader" or term != old_term)),
                          None)
            result["stepdown_ms"] = None if t_down is None else t_down - end
        else:
            result["stepdown_ms"] = 0
    # settled: from heal + 1500 ms to the end, the same single leader in the same term
    settle = end + 1500
    leaders = sim.leader_at(settle)
    changes = [(t, i, term, role) for t, i, term, role in hist if t > settle]
    result["settled"] = len(leaders) == 1 and not any(
        role == "leader" or term != list(leaders.values())[0] for t, i, term, role in changes)
    result["messages_per_s"] = round(sim.messages / (duration / 1000), 1)
    return result


def compare(got, want, case):
    seed = case["seed"]
    if got.get("safety"):
        raise AssertionError(f"seed {seed}: safety violation: {got['safety']}")
    problems = []
    first = got.get("first_leader_ms")
    if first is None or first > TARGETS["first_leader_ms"]:
        problems.append(f"the first leader was elected at {first} ms; the target is within {TARGETS['first_leader_ms']} ms")
    if "failover_ms" in got:
        f = got["failover_ms"]
        if f is None or f > TARGETS["failover_ms"]:
            problems.append(f"after the leader was cut off, the majority side took {f} ms to elect a new leader; "
                            f"the target is {TARGETS['failover_ms']} ms")
        s = got["stepdown_ms"]
        if s is None or s > TARGETS["stepdown_ms"]:
            problems.append(f"after the fault ended, the old leader took {s} ms to step down; the target is "
                            f"{TARGETS['stepdown_ms']} ms")
    if not got.get("settled"):
        problems.append("from 1.5 s after the fault ended to the end of the run, the cluster did not keep one leader "
                        "in one term")
    if got.get("messages_per_s", 0) > TARGETS["messages_per_s"]:
        problems.append(f"{got['messages_per_s']} messages per second across the cluster; the budget is "
                        f"{TARGETS['messages_per_s']}")
    if problems:
        raise AssertionError(f"seed {seed}: " + "; ".join(problems) + f". Your run: {got}")

class _ReferenceNode:
    HEARTBEAT_MS = 50

    def __init__(self, node_id, peers, rng):
        self.id, self.peers, self.rng = node_id, list(peers), rng
        self.term, self.role, self.voted_for = 0, "follower", None
        self.votes = set()
        self.deadline = None
        self.next_heartbeat = 0

    def reset_timer(self, now):
        self.deadline = now + self.rng.randint(150, 300)

    def tick(self, now):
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

    def receive(self, now, src, msg):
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


def reference(seed):
    return _run(_ReferenceNode, seed)


def call(module, args):
    if not hasattr(module, "Node"):
        raise AttributeError("the solution does not define class Node")
    return _run(module.Node, *args)


def functional_cases():
    return [{"_name": f"run {seed}", "seed": seed} for seed in (1, 2, 3, 4)]


def build():
    return Problem(
        slug="elect_through_faults",
        title="Elect a leader through faults",
        difficulty="hard",
        summary="Fix a Raft leader election so a simulated 5-node cluster survives partitions and pauses safely.",
        params=["seed"],
        reference=reference,
        functional_cases=functional_cases,
        compare=compare,
        call=call,
        tags=["Raft", "leader election", "partitions", "safety"],
    )
