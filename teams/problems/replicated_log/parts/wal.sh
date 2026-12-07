#!/bin/bash
# Part "wal": stop at the first torn or corrupt record; never raise on a short tail.
set -e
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
