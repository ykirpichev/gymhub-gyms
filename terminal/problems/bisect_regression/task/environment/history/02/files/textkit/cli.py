import sys

from textkit.dedupe import dedupe


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] != ["dedupe"]:
        print("usage: python3 -m textkit dedupe < in.txt > out.txt", file=sys.stderr)
        return 2
    lines = sys.stdin.read().splitlines()
    for line in dedupe(lines):
        print(line)
    return 0
