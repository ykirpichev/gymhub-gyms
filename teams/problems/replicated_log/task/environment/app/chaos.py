"""Run the cluster through a seeded storm of crashes, partitions and lost messages, then check that the
store kept its promises: no acknowledged write lost, none applied twice, every node applies the same
history, and the cluster recovers.

    python3 chaos.py              # the public seeds
    python3 chaos.py --seed 42    # one storm, with details

The hidden check runs other storms with its own copy of kv/cluster.py.
"""
import argparse
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv import cluster, commit, election, sessions, wal  # noqa: E402

PARTS = SimpleNamespace(encode=wal.encode, recover=wal.recover, handle_vote=election.handle_vote,
                        advance_commit=commit.advance_commit, Sessions=sessions.Sessions)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    seeds = [args.seed] if args.seed is not None else [1, 2, 3, 4, 5]
    bad = 0
    for seed in seeds:
        out = cluster.run(seed, PARTS)
        problems = cluster.check(out)
        bad += bool(problems)
        print(f"seed {seed}: {len(out['acked'])} acked, {out['elections']} elections, {out['crashes']} crashes "
              f"({out['torn']} torn, {out['corrupt']} corrupt writes): " + ("ok" if not problems else "FAILED"))
        for p in problems:
            print("   -", p)
    print("all promises kept" if not bad else f"{bad} of {len(seeds)} storms broke a promise")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
