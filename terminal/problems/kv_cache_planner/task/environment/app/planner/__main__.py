import argparse
import json

from planner import max_concurrent_sequences

ap = argparse.ArgumentParser(prog="python3 -m planner")
ap.add_argument("model", help="config.json of the model")
ap.add_argument("--gpu-gib", type=float, required=True)
ap.add_argument("--context", type=int, required=True)
ap.add_argument("--weights", default="bf16")
ap.add_argument("--kv", default="bf16")
args = ap.parse_args()
with open(args.model) as f:
    cfg = json.load(f)
print(max_concurrent_sequences(cfg, args.gpu_gib, args.context, args.weights, args.kv))
