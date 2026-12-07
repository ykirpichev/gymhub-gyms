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
    1: [{"kind": "cut_leader", "with": 1, "start": 2500, "end": 4500}],
    2: [{"kind": "cut_follower", "pick": 1, "start": 2000, "end": 4500}],
    3: [{"kind": "pause_leader", "start": 2500, "end": 4000}],
    4: [{"kind": "cut_follower", "pick": 2, "start": 1500, "end": 3000},
        {"kind": "cut_leader", "with": 0, "start": 3500, "end": 5000}],
}
DURATION, CLIENT_EVERY, CLIENT_STOP = 9000, 20, 7500
TARGET_COMMITTED = 0.95


def _run(node_class, seed):
    import copy as _copy
    faults = _copy.deepcopy(SCENARIOS[seed])
    sim = _Cluster(node_class, seed, 5, DURATION, faults, 0.01, log=True, client_every=CLIENT_EVERY,
                   client_stop=CLIENT_STOP)
    result = {"safety": None}
    try:
        sim.run()
    except SafetyViolation as e:
        result["safety"] = str(e)
        return result
    logs = [[list(e) for e in node.log] for node in sim.nodes]
    commits = [node.commit_index for node in sim.nodes]
    result["commit_index"] = commits
    result["log_lengths"] = [len(log) for log in logs]
    result["in_sync"] = len(set(map(str, logs))) == 1 and len(set(commits)) == 1 and commits[0] == len(logs[0])
    committed = [cmd for _, cmd in sim.committed]
    result["duplicates"] = len(committed) - len(set(committed))
    done = set(committed)
    calm = [cmd for t, cmd in sim.sent if not any(f["start"] - 100 <= t <= f["end"] + 700 for f in faults)]
    result["offered"] = len(sim.sent)
    result["calm_committed"] = round(sum(1 for c in calm if c in done) / max(1, len(calm)), 4)
    result["messages_per_s"] = round(sim.messages / (DURATION / 1000), 1)
    return result


def compare(got, want, case):
    seed = case["seed"]
    if got.get("safety"):
        raise AssertionError(f"seed {seed}: safety violation: {got['safety']}")
    problems = []
    if not got["in_sync"]:
        problems.append(f"1.5 s after the last command, the five logs are not identical and fully committed "
                        f"(log lengths {got['log_lengths']}, commit_index {got['commit_index']})")
    if got["duplicates"]:
        problems.append(f"{got['duplicates']} commands were committed more than once")
    if got["calm_committed"] < TARGET_COMMITTED:
        problems.append(f"only {got['calm_committed']:.1%} of the commands sent while the cluster was healthy were "
                        f"committed; the target is {TARGET_COMMITTED:.0%}")
    if problems:
        raise AssertionError(f"seed {seed}: " + "; ".join(problems) + f". Your run: {got}")

class _ReferenceNode:
    HEARTBEAT_MS = 50
    BATCH = 64

    def __init__(self, node_id, peers, rng):
        self.id, self.peers, self.rng = node_id, list(peers), rng
        self.term, self.role, self.voted_for = 0, "follower", None
        self.log, self.commit_index = [], 0
        self.votes = set()
        self.deadline = None
        self.next_heartbeat = 0
        self.next_index, self.match_index = {}, {}

    # -- helpers ---------------------------------------------------------------
    def reset_timer(self, now):
        self.deadline = now + self.rng.randint(150, 300)

    def last_term(self):
        return self.log[-1][0] if self.log else 0

    def append_for(self, peer):
        prev = self.next_index[peer]
        return {"type": "append", "term": self.term, "prev_index": prev,
                "prev_term": self.log[prev - 1][0] if prev else 0,
                "entries": self.log[prev:prev + self.BATCH], "commit": self.commit_index}

    def heartbeat(self, now):
        self.next_heartbeat = now + self.HEARTBEAT_MS
        return [(p, self.append_for(p)) for p in self.peers]

    # -- the three entry points ------------------------------------------------
    def tick(self, now):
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

    def submit(self, now, command):
        if self.role == "leader":
            self.log.append([self.term, command])
        return []

    def receive(self, now, src, msg):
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
        slug="replicate_log",
        title="Replicate the log",
        difficulty="hard",
        summary="Fix Raft log replication so committed commands survive partitions, pauses and stale leaders.",
        params=["seed"],
        reference=reference,
        functional_cases=functional_cases,
        compare=compare,
        call=call,
        tags=["Raft", "log replication", "safety"],
    )
