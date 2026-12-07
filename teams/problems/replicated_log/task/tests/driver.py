"""Runs as uid 65534: the only process that imports the participant's code. Runs one scenario (argv[1])
and prints one JSON line of observations. The cluster is the verifier's own copy (/tmp/kvs/cluster.py),
never the workspace's."""
import importlib.util
import json
import sys
from types import SimpleNamespace

sys.path.insert(0, "/app")
from kv import commit, election, sessions, wal  # noqa: E402

spec = importlib.util.spec_from_file_location("verifier_cluster", "/tmp/kvs/cluster.py")
cluster = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cluster)

E = [{"term": t, "client": f"c{i}", "seq": i, "op": ["append", "k", f"v{i}"]} for i, t in enumerate([1, 1, 2, 2], 1)]


def seqs(entries):
    return [e["seq"] for e in entries]


# --- part: wal -----------------------------------------------------------------------------------
def wal_roundtrip():
    data = b"".join(wal.encode(e) for e in E)
    return {"all": seqs(wal.recover(data)), "empty": wal.recover(b"")}


def wal_torn_tail():
    full = b"".join(wal.encode(e) for e in E[:3])
    keep = len(full) - len(wal.encode(E[2]))
    seen = set()
    for cut in range(keep + 1, len(full)):
        try:
            seen.add(tuple(seqs(wal.recover(full[:cut]))))
        except Exception as exc:  # noqa: BLE001
            seen.add(f"raised {type(exc).__name__}")
    return {"seen": sorted(map(str, seen))}


def wal_corrupt_middle():
    parts = [wal.encode(e) for e in E]
    bad = bytearray(parts[1])
    bad[12] ^= 0x5A
    data = parts[0] + bytes(bad) + parts[2] + parts[3]
    try:
        return {"got": seqs(wal.recover(data))}
    except Exception as exc:  # noqa: BLE001
        return {"got": f"raised {type(exc).__name__}"}


# --- part: election ------------------------------------------------------------------------------
def vote(term, voted_for, my_last, req):
    granted, state = election.handle_vote({"term": term, "voted_for": voted_for}, my_last[0], my_last[1], dict(req))
    return [bool(granted), state["term"], state["voted_for"]]


def R(term, cand, last_term, last_index):
    return {"term": term, "candidate": cand, "last_term": last_term, "last_index": last_index}


def election_rules():
    return {
        "older_term": vote(5, None, (3, 10), R(4, "b", 9, 99)),
        "newer_term_clears_vote": vote(5, "a", (3, 10), R(6, "b", 3, 10)),
        "already_voted": vote(5, "a", (3, 10), R(5, "b", 3, 10)),
        "same_again": vote(5, "a", (3, 10), R(5, "a", 3, 10)),
        "higher_term_shorter_log": vote(5, None, (3, 10), R(6, "b", 4, 2)),
        "lower_term_longer_log": vote(5, None, (3, 10), R(6, "b", 2, 50)),
        "same_term_shorter": vote(5, None, (3, 10), R(6, "b", 3, 9)),
        "equal_logs": vote(5, None, (3, 10), R(5, "b", 3, 10)),
        "empty_logs": vote(0, None, (0, 0), R(1, "b", 0, 0)),
    }


# --- part: commit --------------------------------------------------------------------------------
def commit_rules():
    ac = commit.advance_commit
    return {
        "five": ac([5, 5, 3, 1, 0], [3] * 5, 3, 0),
        "four": ac([4, 4, 2, 2], [1] * 4, 1, 0),
        "three_none": ac([2, 0, 0], [1, 1], 1, 0),
        "old_term_alone": ac([4, 1, 3, 3, 3], [1, 2, 2, 4], 4, 1),
        "old_term_with_new": ac([4, 4, 4, 3, 3], [1, 2, 2, 4], 4, 1),
        "no_new": ac([3, 3, 3], [2, 2, 2], 2, 3),
    }


# --- part: sessions ------------------------------------------------------------------------------
def sessions_rules():
    s, store = sessions.Sessions(), {}
    out = {}
    out["a1"] = s.apply("a", 1, ["append", "k", "a1"], store)
    out["b1"] = s.apply("b", 1, ["append", "k", "b1"], store)
    out["a1_retry"] = s.apply("a", 1, ["append", "k", "a1"], store)
    out["a2"] = s.apply("a", 2, ["append", "j", "a2"], store)
    out["a1_late"] = s.apply("a", 1, ["append", "k", "a1"], store)
    out["b1_retry"] = s.apply("b", 1, ["append", "k", "b1"], store)
    out["c5"] = s.apply("c", 5, ["append", "k", "c5"], store)
    out["store"] = store
    return out


# --- the system ----------------------------------------------------------------------------------
def system():
    parts = SimpleNamespace(encode=wal.encode, recover=wal.recover, handle_vote=election.handle_vote,
                            advance_commit=commit.advance_commit, Sessions=sessions.Sessions)
    runs = []
    for seed in [int(s) for s in sys.argv[2].split(",")]:
        out = cluster.run(seed, parts)
        runs.append({"seed": seed, "errors": out["errors"][:5], "acked": out["acked"], "nodes": out["nodes"]})
    return {"runs": runs}


print(json.dumps(globals()[sys.argv[1]]()), flush=True)
