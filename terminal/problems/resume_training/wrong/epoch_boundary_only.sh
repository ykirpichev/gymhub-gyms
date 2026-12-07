#!/bin/bash
# Wrong: restores rng, momentum and step but restarts the current epoch (no order/position).
python3 - <<'PY'
from pathlib import Path
p = Path("/app/trainer/core.py")
s = p.read_text()
start = s.index("    def state_dict(self):")
s = s[:start] + """    def state_dict(self):
        v, internal, g = self.rng.getstate()
        return {"w": self.w, "velocity": self.velocity, "step": self.step, "epoch": self.epoch,
                "rng": [v, list(internal), g]}

    def load_state_dict(self, state):
        self.w, self.velocity = list(state["w"]), list(state["velocity"])
        self.step, self.epoch = state["step"], state["epoch"]
        v, internal, g = state["rng"]
        self.rng.setstate((v, tuple(internal), g))
"""
p.write_text(s)
PY
