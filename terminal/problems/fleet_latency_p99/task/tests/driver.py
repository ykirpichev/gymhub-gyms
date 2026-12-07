"""Runs as uid 65534: the only process that imports the participant's code. One JSON case per line in
({"histograms", "q"}), one JSON answer per line out."""
import json
import math
import sys

sys.path.insert(0, "/app")
from metrics import fleet_quantile  # noqa: E402

for line in sys.stdin:
    c = json.loads(line)
    try:
        v = fleet_quantile(c["histograms"], c["q"])
        out = "inf" if v == math.inf else v if v is None or isinstance(v, (int, float)) else repr(v)
    except ValueError:
        out = "ValueError"
    except Exception as exc:  # noqa: BLE001
        out = f"raised {type(exc).__name__}"
    print(json.dumps(out), flush=True)
