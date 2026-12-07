"""The cluster, simulated (shared: nobody owns it, and the fix is not in here).

Five nodes run a small Raft: leader election, log replication, commit, and a key-value state machine
behind exactly-once client sessions. Time moves in ticks. A seeded schedule of faults crashes nodes
(sometimes in the middle of writing their log), cuts the network into two sides, and drops messages;
four clients keep appending values and retry when they get no answer. At the end the network heals and
the cluster gets quiet time to catch up.

`run(seed, parts)` returns what happened; `check(outcome)` lists what went wrong. The hidden check uses
its own copy of this file.
"""
import random

N = 5
CLIENTS = 4
OPS_PER_CLIENT = 40
FAULTS_UNTIL = 1200
CLIENTS_UNTIL = 1600
END = 1900
HEARTBEAT = 2
CLIENT_TIMEOUT = 25


class Node:
    def __init__(self, nid, parts):
        self.id, self.p = nid, parts
        self.term, self.voted_for = 0, None  # persisted reliably (a separate small file, not the log)
        self.wal = b""  # the log on disk
        self.log = []  # [{"term", "client", "seq", "op"}]
        self.up = True
        self.restart_at = 0
        self.volatile()

    def volatile(self):
        self.role = "follower"
        self.commit = 0
        self.applied = 0
        self.store, self.sessions = {}, self.p.Sessions()
        self.applied_log = []  # (term, client, seq) of each applied entry, from index 1
        self.votes = set()
        self.next_index, self.match_index = {}, {}
        self.leader_hint = None
        self.replies = {}  # (client, seq) -> reply, for answering clients
        self.pending = set()  # (client, seq) the leader appended and must answer once applied
        self.timeout_at = 0

    def last(self):
        return (self.log[-1]["term"] if self.log else 0), len(self.log)

    def persist_append(self, entries):
        for e in entries:
            self.wal += self.p.encode(e)
        self.log.extend(entries)

    def persist_truncate(self, keep):
        self.log = self.log[:keep]
        self.wal = b"".join(self.p.encode(e) for e in self.log)


def run(seed, parts):
    rng = random.Random(seed)
    nodes = [Node(i, parts) for i in range(N)]
    out = {"errors": [], "acked": {}, "events": 0, "elections": 0, "crashes": 0, "torn": 0, "corrupt": 0}
    inflight = []  # (deliver_at, src, dst, msg)
    side = [0] * N  # network sides: messages cross only within a side
    tick = 0

    def send(src, dst, msg):
        if rng.random() < 0.03:
            return
        inflight.append((tick + rng.randint(1, 3), src, dst, msg))

    def reset_timeout(n):
        n.timeout_at = tick + rng.randint(12, 24)

    def apply_committed(n):
        while n.applied < n.commit:
            e = n.log[n.applied]
            n.applied += 1
            if e["op"] == ["noop"]:
                n.applied_log.append((e["term"], "", 0))
                continue
            try:
                reply = n.sessions.apply(e["client"], e["seq"], e["op"], n.store)
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"node {n.id} sessions.apply raised {type(exc).__name__}: {exc}")
                reply = None
            n.applied_log.append((e["term"], e["client"], e["seq"]))
            n.replies[(e["client"], e["seq"])] = reply

    def become_follower(n, term):
        if term > n.term:
            n.term, n.voted_for = term, None
        n.role = "follower"

    def start_election(n):
        n.term += 1
        n.voted_for = n.id
        n.role = "candidate"
        n.votes = {n.id}
        out["elections"] += 1
        reset_timeout(n)
        lt, li = n.last()
        for m in range(N):
            if m != n.id:
                send(n.id, m, {"t": "vote", "term": n.term, "candidate": n.id, "last_term": lt, "last_index": li})

    def become_leader(n):
        n.role = "leader"
        n.leader_hint = n.id
        n.next_index = {m: len(n.log) + 1 for m in range(N)}
        n.match_index = {m: 0 for m in range(N)}
        n.match_index[n.id] = len(n.log)
        # a no-op entry of the new term lets earlier entries commit (Raft, section 5.4.2)
        n.persist_append([{"term": n.term, "client": "", "seq": 0, "op": ["noop"]}])
        n.match_index[n.id] = len(n.log)
        heartbeat(n)

    def heartbeat(n):
        for m in range(N):
            if m == n.id:
                continue
            ni = n.next_index[m]
            prev = ni - 1
            send(n.id, m, {"t": "append", "term": n.term, "leader": n.id, "prev_index": prev,
                           "prev_term": n.log[prev - 1]["term"] if prev >= 1 else 0,
                           "entries": [dict(e) for e in n.log[ni - 1: ni - 1 + 20]], "commit": n.commit})

    def leader_commit(n):
        try:
            new = n.p.advance_commit([n.match_index[m] for m in range(N)], [e["term"] for e in n.log], n.term, n.commit)
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"node {n.id} advance_commit raised {type(exc).__name__}: {exc}")
            return
        if isinstance(new, int) and new > n.commit:
            n.commit = min(new, len(n.log))
            apply_committed(n)

    def crash(n, torn_write=None):
        n.up = False
        n.restart_at = tick + rng.randint(5, 25)
        out["crashes"] += 1
        if torn_write:  # the crash hit while these entries were being written
            data = b"".join(n.p.encode(e) for e in torn_write)
            if rng.random() < 0.5 and len(torn_write) >= 2:
                k = rng.randrange(len(torn_write) - 1)  # a bad sector in one record that is not the last
                start = sum(len(n.p.encode(e)) for e in torn_write[:k])
                pos = start + 8 + rng.randrange(len(n.p.encode(torn_write[k])) - 8)
                data = data[:pos] + bytes([data[pos] ^ 0x5A]) + data[pos + 1:]
                out["corrupt"] += 1
            else:
                data = data[: rng.randrange(1, len(data))]  # cut short
                out["torn"] += 1
            n.wal += data

    def restart(n):
        n.up = True
        n.volatile()
        try:
            n.log = list(n.p.recover(n.wal))
        except Exception as exc:  # noqa: BLE001
            out["errors"].append(f"node {n.id} could not recover its log: {type(exc).__name__}: {exc}")
            n.log = []
        n.wal = b"".join(n.p.encode(e) for e in n.log)  # recovery rewrites a clean log
        reset_timeout(n)

    def on_message(n, src, msg):
        if msg["t"] == "vote":
            lt, li = n.last()
            try:
                granted, state = n.p.handle_vote({"term": n.term, "voted_for": n.voted_for}, lt, li, dict(msg))
            except Exception as exc:  # noqa: BLE001
                out["errors"].append(f"node {n.id} handle_vote raised {type(exc).__name__}: {exc}")
                return
            if state["term"] > n.term:
                n.role = "follower"
            n.term, n.voted_for = state["term"], state["voted_for"]
            if granted:
                reset_timeout(n)
            send(n.id, src, {"t": "voted", "term": n.term, "granted": bool(granted)})
        elif msg["t"] == "voted":
            if msg["term"] > n.term:
                become_follower(n, msg["term"])
            elif n.role == "candidate" and msg["term"] == n.term and msg["granted"]:
                n.votes.add(src)
                if len(n.votes) > N // 2:
                    become_leader(n)
        elif msg["t"] == "append":
            if msg["term"] < n.term:
                send(n.id, src, {"t": "appended", "term": n.term, "ok": False, "match": 0})
                return
            become_follower(n, msg["term"])
            n.leader_hint = msg["leader"]
            reset_timeout(n)
            prev = msg["prev_index"]
            if prev > len(n.log) or (prev >= 1 and n.log[prev - 1]["term"] != msg["prev_term"]):
                send(n.id, src, {"t": "appended", "term": n.term, "ok": False, "match": 0, "hint": min(prev, len(n.log))})
                return
            new = []
            for i, e in enumerate(msg["entries"]):
                idx = prev + 1 + i
                if idx <= len(n.log):
                    if n.log[idx - 1]["term"] != e["term"]:
                        if idx <= n.commit:
                            out["errors"].append(f"node {n.id} was told to overwrite committed entry {idx}")
                        n.persist_truncate(idx - 1)
                        new = msg["entries"][i:]
                        break
                else:
                    new = msg["entries"][i:]
                    break
            if new and rng.random() < 0.012:
                crash(n, torn_write=new)
                return
            n.persist_append(new)
            match = prev + len(msg["entries"])
            if msg["commit"] > n.commit:
                n.commit = min(msg["commit"], match)
                apply_committed(n)
            send(n.id, src, {"t": "appended", "term": n.term, "ok": True, "match": match})
        elif msg["t"] == "appended":
            if msg["term"] > n.term:
                become_follower(n, msg["term"])
                return
            if n.role != "leader" or msg["term"] != n.term:
                return
            if msg["ok"]:
                n.match_index[src] = max(n.match_index[src], msg["match"])
                n.next_index[src] = n.match_index[src] + 1
                leader_commit(n)
            else:
                n.next_index[src] = max(1, min(n.next_index[src] - 1, msg.get("hint", n.next_index[src]) + 1))
        elif msg["t"] == "request":
            key = (msg["client"], msg["seq"])
            if n.role != "leader":
                send(n.id, src, {"t": "reply", "client": msg["client"], "seq": msg["seq"], "ok": False, "hint": n.leader_hint})
                return
            if key in n.replies and n.replies[key] is not None:
                send(n.id, src, {"t": "reply", "client": msg["client"], "seq": msg["seq"], "ok": True, "reply": n.replies[key]})
                return
            n.persist_append([{"term": n.term, "client": msg["client"], "seq": msg["seq"], "op": msg["op"]}])
            n.match_index[n.id] = len(n.log)
            n.pending.add(key)

    # clients are endpoints N .. N + CLIENTS - 1; they are always on every side
    clients = [{"id": f"c{c}", "seq": 1, "target": rng.randrange(N), "sent_at": -999, "done": False} for c in range(CLIENTS)]
    schedule = []
    t = 60
    while t < FAULTS_UNTIL:
        kind = rng.choice(["crash", "crash", "partition", "partition_leader"])
        schedule.append((t, kind, rng.randint(40, 120)))
        t += rng.randint(60, 140)
    heal_at = None

    for n in nodes:
        reset_timeout(n)
    while tick < END:
        tick += 1
        # faults
        for (at, kind, dur) in schedule:
            if at != tick:
                continue
            if kind == "crash":
                victims = [n for n in nodes if n.up]
                if len([n for n in nodes if n.up]) > N // 2 + 1:
                    crash(rng.choice(victims))
            else:
                leader = next((n for n in nodes if n.up and n.role == "leader"), None)
                minority = rng.sample(range(N), rng.choice([1, 2]))
                if kind == "partition_leader" and leader is not None and leader.id not in minority:
                    minority[0] = leader.id
                for i in range(N):
                    side[i] = 1 if i in minority else 0
                heal_at = tick + dur
        if heal_at is not None and tick >= heal_at:
            side = [0] * N
            heal_at = None
        for n in nodes:
            if not n.up and tick >= n.restart_at:
                restart(n)
        # network
        due = [m for m in inflight if m[0] <= tick]
        inflight = [m for m in inflight if m[0] > tick]
        for _, src, dst, msg in due:
            if dst >= N:  # to a client
                c = clients[dst - N]
                if msg["seq"] != c["seq"] or c["done"]:
                    continue
                if msg["ok"]:
                    out["acked"][f"{c['id']}:{c['seq']}"] = msg["reply"]
                    c["seq"] += 1
                    c["sent_at"] = -999
                    c["done"] = c["seq"] > OPS_PER_CLIENT
                elif msg.get("hint") is not None:
                    c["target"] = msg["hint"]
                continue
            n = nodes[dst]
            if not n.up:
                continue
            if src < N and side[src] != side[dst]:
                continue
            out["events"] += 1
            on_message(n, src, msg)
        # nodes
        for n in nodes:
            if not n.up:
                continue
            if n.role == "leader":
                if tick % HEARTBEAT == 0:
                    heartbeat(n)
                leader_commit(n)
                for key in sorted(n.pending):
                    if key in n.replies:
                        n.pending.discard(key)
                        cidx = int(key[0][1:])
                        send(n.id, N + cidx, {"t": "reply", "client": key[0], "seq": key[1], "ok": True, "reply": n.replies[key]})
            elif tick >= n.timeout_at:
                start_election(n)
        # clients
        if tick < CLIENTS_UNTIL:
            for ci, c in enumerate(clients):
                if c["done"] or tick - c["sent_at"] < CLIENT_TIMEOUT:
                    continue
                if c["sent_at"] >= 0:
                    c["target"] = rng.randrange(N)  # no answer: try someone else
                c["sent_at"] = tick
                inflight.append((tick + rng.randint(1, 3), N + ci, c["target"],
                                 {"t": "request", "client": c["id"], "seq": c["seq"], "op": ["append", f"k{rng.randrange(3)}", f"{c['id']}:{c['seq']}"]}))
    out["nodes"] = [{"up": n.up, "term": n.term, "role": n.role, "commit": n.commit,
                     "log": [(e["term"], e["client"], e["seq"]) for e in n.log],
                     "applied": [list(x) for x in n.applied_log], "store": n.store} for n in nodes]
    return out


def check(out):
    """What went wrong, as a list of sentences (empty: the store kept every promise)."""
    problems = list(dict.fromkeys(out["errors"]))[:5]
    nodes = out["nodes"]
    applied = [n["applied"] for n in nodes]
    longest = max(applied, key=len)
    for i, a in enumerate(applied):
        if a != longest[: len(a)]:
            problems.append(f"node {i} applied a different history than another node (state machines diverged)")
            break
    leaders = [i for i, n in enumerate(nodes) if n["role"] == "leader" and n["up"]]
    if not leaders:
        problems.append("no leader at the end, after a quiet period")
    else:
        store = nodes[leaders[-1]]["store"]
        values = [v for lst in store.values() for v in lst]
        if len(values) != len(set(values)):
            dup = sorted({v for v in values if values.count(v) > 1})[:3]
            problems.append(f"operations applied more than once: {dup}")
        lost = sorted(k for k in out["acked"] if k not in set(values))
        if lost:
            problems.append(f"{len(lost)} acknowledged writes are missing, e.g. {lost[:3]}")
    behind = [i for i, n in enumerate(nodes) if len(n["applied"]) < len(longest)]
    if behind:
        problems.append(f"nodes {behind} never caught up")
    if len(out["acked"]) < CLIENTS * OPS_PER_CLIENT * 0.9:
        problems.append(f"only {len(out['acked'])} of {CLIENTS * OPS_PER_CLIENT} writes were acknowledged")
    return problems
