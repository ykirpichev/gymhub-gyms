#!/bin/bash
# Part "election": a newer term clears the vote; "up to date" compares last term first, then length.
set -e
python3 - <<'PY'
p = "/app/kv/election.py"
s = open(p).read()
old = s[s.index("    state = dict(state)"):]
s = s.replace(old, '''    state = dict(state)
    if req["term"] < state["term"]:
        return False, state
    if req["term"] > state["term"]:
        state["term"], state["voted_for"] = req["term"], None
    up_to_date = (req["last_term"], req["last_index"]) >= (my_last_term, my_last_index)
    if state["voted_for"] in (None, req["candidate"]) and up_to_date:
        state["voted_for"] = req["candidate"]
        return True, state
    return False, state
''')
open(p, "w").write(s)
PY
