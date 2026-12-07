#!/bin/bash
# Part "sessions": remember the last seq and reply per client; ignore old duplicates.
set -e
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
