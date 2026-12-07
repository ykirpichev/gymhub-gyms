import sys

from textkit.dedupe import dedupe


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["dedupe"]:
        print("usage: python3 -m textkit dedupe [--stats] < in.txt > out.txt", file=sys.stderr)
        return 2
    lines = sys.stdin.read().splitlines()
    stats = {}
    kept = dedupe(lines, stats)
    for line in kept:
        print(line)
    if "--stats" in argv:
        print(f"dropped {len(lines) - len(kept)} of {len(lines)} lines", file=sys.stderr)
        for key, n in sorted(stats.items(), key=lambda kv: -kv[1])[:5]:
            print(f"  {n:6d}  {key[:60]}", file=sys.stderr)
    return 0
