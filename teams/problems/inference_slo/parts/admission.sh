#!/bin/bash
# Part "admission": shed when the queue is full or the request can never run.
set -e
python3 - <<'PY'
p = "/app/serve/admission.py"
s = open(p).read()
old = s[s.index("    def admit"):]
s = s.replace(old, '''    def admit(self, req, queue_len):
        if queue_len >= self.max_queue:
            return False
        if req.prompt > self.max_batch_tokens:
            return False
        return self.allocator.blocks_for(req.prompt + req.max_new) <= self.allocator.num_blocks
''')
open(p, "w").write(s)
PY
