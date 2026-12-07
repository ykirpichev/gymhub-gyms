#!/usr/bin/env python3
"""python3 train.py --config cfg.json --steps N [--resume ckpt.json] [--save ckpt.json]

Trains until global step N (nothing to do if already there), then prints {"step", "w"} as JSON."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from trainer.core import Trainer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--resume")
    ap.add_argument("--save")
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    trainer = Trainer(cfg)
    if args.resume:
        with open(args.resume) as f:
            trainer.load_state_dict(json.load(f))
    while trainer.step < args.steps:
        trainer.train_step()
    if args.save:
        with open(args.save, "w") as f:
            json.dump(trainer.state_dict(), f)
    print(json.dumps({"step": trainer.step, "w": trainer.w}))


if __name__ == "__main__":
    main()
