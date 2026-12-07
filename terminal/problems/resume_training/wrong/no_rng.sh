#!/bin/bash
# Wrong: saves everything except the random generator's state.
python3 - <<'PY'
from pathlib import Path
p = Path("/app/trainer/core.py")
s = p.read_text()
start = s.index("    def state_dict(self):")
s = s[:start] + """    def state_dict(self):
        return {"w": self.w, "velocity": self.velocity, "step": self.step, "epoch": self.epoch,
                "order": self.order, "pos": self.pos}

    def load_state_dict(self, state):
        self.w, self.velocity = list(state["w"]), list(state["velocity"])
        self.step, self.epoch, self.order, self.pos = state["step"], state["epoch"], list(state["order"]), state["pos"]
"""
p.write_text(s)
PY
