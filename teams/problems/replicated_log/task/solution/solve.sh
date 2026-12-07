#!/bin/bash
# Reference: every part fixed (the same scripts as parts/*.sh, in order).
set -e

# --- part: wal
python3 - <<'PY'
p = "/app/kv/wal.py"
s = open(p).read()
old = s[s.index("    entries, pos = [], 0"):]
s = s.replace(old, '''    entries, pos = [], 0
    while pos + HEADER.size <= len(data):
        length, crc = HEADER.unpack_from(data, pos)
        start, end = pos + HEADER.size, pos + HEADER.size + length
        if end > len(data):
            break  # torn: the crash cut the record short
        payload = data[start:end]
        if zlib.crc32(payload) != crc:
            break  # corrupt: nothing after it can be trusted
        try:
            entries.append(json.loads(payload))
        except ValueError:
            break
        pos = end
    return entries
''')
open(p, "w").write(s)
PY

# --- part: election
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

# --- part: commit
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

# --- part: sessions
python3 - <<'PY'
p = "/app/kv/sessions.py"
s = open(p).read()
start = s.index("    def __init__(self):")
end = s.index("def run(op, store):")
s = s[:start] + '''    def __init__(self):
        self._last = {}  # client -> (seq, reply)

    def apply(self, client, seq, op, store):
        last_seq, last_reply = self._last.get(client, (0, None))
        if seq < last_seq:
            return None
        if seq == last_seq:
            return last_reply
        reply = run(op, store)
        self._last[client] = (seq, reply)
        return reply


''' + s[end:]
open(p, "w").write(s)
PY
