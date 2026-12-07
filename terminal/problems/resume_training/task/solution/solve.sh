#!/bin/bash
set -e
python3 - <<'PY'
from pathlib import Path
p = Path("/app/trainer/core.py")
s = p.read_text()
start = s.index("    def state_dict(self):")
s = s[:start] + '''    def state_dict(self):
        version, internal, gauss_next = self.rng.getstate()
        return {"w": self.w, "velocity": self.velocity, "step": self.step, "epoch": self.epoch,
                "order": self.order, "pos": self.pos, "rng": [version, list(internal), gauss_next]}

    def load_state_dict(self, state):
        self.w = list(state["w"])
        self.velocity = list(state["velocity"])
        self.step = state["step"]
        self.epoch = state["epoch"]
        self.order = list(state["order"])
        self.pos = state["pos"]
        version, internal, gauss_next = state["rng"]
        self.rng.setstate((version, tuple(internal), gauss_next))
'''
p.write_text(s)
PY
