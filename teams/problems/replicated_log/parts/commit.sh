#!/bin/bash
# Part "commit": a strict majority, and only entries of the leader's current term are counted.
set -e
python3 - <<'PY'
p = "/app/kv/commit.py"
s = open(p).read()
old = s[s.index("    cluster = len(match_index)"):]
s = s.replace(old, '''    cluster = len(match_index)
    best = commit
    for n in range(commit + 1, len(log_terms) + 1):
        if log_terms[n - 1] == current_term and sum(1 for m in match_index if m >= n) > cluster // 2:
            best = n
    return best
''')
open(p, "w").write(s)
PY
