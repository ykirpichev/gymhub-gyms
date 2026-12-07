import json
import sys

from metrics import fleet_quantile

with open(sys.argv[1]) as f:
    hists = json.load(f)
for q in (0.5, 0.9, 0.99):
    print(f"p{round(q * 100)} {fleet_quantile(hists, q)}")
