"""Root harness for resume-training: never imports /app. Runs `python3 /app/train.py` as uid 65534 in a
scratch folder: uninterrupted runs must match the reference trainer below exactly, and interrupted and
resumed runs must match the uninterrupted ones exactly. Writes /logs/verifier/reward.json."""
import json
import os
import random
import subprocess
import tempfile

# ---- reference: the training as it is today (trainer/core.py without checkpointing) ----
"""A deliberately tiny trainer with the moving parts of a real one: a seeded dataset, shuffled
minibatches, gradient noise, SGD with momentum and a warmup + cosine learning-rate schedule.
Pure Python, so every run is bit-for-bit reproducible."""
import math
import random


def make_data(cfg):
    rng = random.Random(cfg["data_seed"])
    true_w = [rng.uniform(-2.0, 2.0) for _ in range(cfg["dim"])]
    data = []
    for _ in range(cfg["n"]):
        x = [rng.gauss(0.0, 1.0) for _ in range(cfg["dim"])]
        y = sum(a * b for a, b in zip(true_w, x)) + rng.gauss(0.0, 0.1)
        data.append((x, y))
    return data


def lr_at(cfg, step):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    progress = min(1.0, (step - cfg["warmup"]) / max(1, cfg["total_steps"] - cfg["warmup"]))
    return cfg["lr"] * 0.5 * (1.0 + math.cos(math.pi * progress))


class Trainer:
    def __init__(self, cfg):
        self.cfg = cfg
        self.data = make_data(cfg)
        self.w = [0.0] * cfg["dim"]
        self.velocity = [0.0] * cfg["dim"]
        self.step = 0
        self.epoch = 0
        self.rng = random.Random(cfg["seed"])
        self.order = []
        self.pos = 0

    def next_batch(self):
        bs = self.cfg["batch_size"]
        if self.pos + bs > len(self.order):  # start a new epoch; the last partial batch is dropped
            self.order = list(range(len(self.data)))
            self.rng.shuffle(self.order)
            self.pos = 0
            self.epoch += 1
        batch = self.order[self.pos:self.pos + bs]
        self.pos += bs
        return batch

    def train_step(self):
        batch = self.next_batch()
        dim = self.cfg["dim"]
        grad = [0.0] * dim
        for i in batch:
            x, y = self.data[i]
            err = sum(a * b for a, b in zip(self.w, x)) - y
            for j in range(dim):
                grad[j] += 2.0 * err * x[j] / len(batch)
        for j in range(dim):
            grad[j] += self.cfg["noise"] * self.rng.gauss(0.0, 1.0)
        lr = lr_at(self.cfg, self.step)
        for j in range(dim):
            self.velocity[j] = self.cfg["momentum"] * self.velocity[j] + grad[j]
            self.w[j] -= lr * self.velocity[j]
        self.step += 1


def reference(cfg, steps):
    t = Trainer(cfg)
    while t.step < steps:
        t.train_step()
    return t.w


# ---- the participant's train.py ----
WORK = tempfile.mkdtemp(prefix="train-")
os.chmod(WORK, 0o1777)  # root has no CAP_DAC_OVERRIDE: a sticky shared folder, root-owned configs stay read-only


def run(args):
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                               "timeout", "-s", "KILL", "20", "python3", "-s", "-E", "/app/train.py", *args],
                              capture_output=True, text=True, timeout=25, cwd=WORK,
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": WORK, "PYTHONDONTWRITEBYTECODE": "1"})
    except subprocess.TimeoutExpired:
        return None, "timed out"
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1]), ""
    except (IndexError, ValueError):
        return None, f"exit {proc.returncode}: {proc.stderr[-400:].strip()}"


def random_cfg(rng):
    n = rng.randint(20, 150)
    bs = rng.choice([b for b in (1, 3, 7, 8, 16, 32) if b <= n])
    total = rng.randint(40, 250)
    return {"dim": rng.randint(2, 8), "n": n, "data_seed": rng.randint(0, 10 ** 6), "seed": rng.randint(0, 10 ** 6),
            "batch_size": bs, "lr": rng.choice([0.01, 0.02, 0.05]), "warmup": rng.randint(1, 30), "total_steps": total,
            "momentum": rng.choice([0.0, 0.5, 0.9, 0.95]), "noise": rng.choice([0.0, 0.001, 0.01, 0.1])}


def main():
    rng = random.Random()  # unseeded: fresh configs and interruption points every verification
    cfgs = [{"dim": 6, "n": 100, "data_seed": 1, "seed": 7, "batch_size": 16, "lr": 0.05, "warmup": 20,
             "total_steps": 300, "momentum": 0.9, "noise": 0.01}] + [random_cfg(rng) for _ in range(5)]
    checks = []
    for c, cfg in enumerate(cfgs):
        cfg_path = os.path.join(WORK, f"cfg{c}.json")
        with open(cfg_path, "w") as f:
            json.dump(cfg, f)
        os.chmod(cfg_path, 0o644)
        steps = cfg["total_steps"]
        want = reference(cfg, steps)
        got, err = run(["--config", cfg_path, "--steps", str(steps)])
        checks.append((f"cfg{c}_uninterrupted", got is not None and got.get("w") == want,
                       err or "the training itself changed (uninterrupted weights differ from today's)"))
        per_epoch = cfg["n"] // cfg["batch_size"]
        splits = [[steps // 2], [per_epoch + 1 if per_epoch + 1 < steps else 1],
                  sorted(rng.sample(range(1, steps), 3)), [steps]]
        for s, cuts in enumerate(splits):
            ckpt = os.path.join(WORK, f"ckpt{c}_{s}.json")
            got, err = None, ""
            for i, cut in enumerate(cuts + [steps]):
                args = ["--config", cfg_path, "--steps", str(cut), "--save", ckpt]
                if i:
                    args += ["--resume", ckpt]
                got, err = run(args)
                if got is None:
                    break
            ok = got is not None and got.get("w") == want and got.get("step") == steps
            checks.append((f"cfg{c}_resume_at_{'_'.join(map(str, cuts))}", ok,
                           err or "resumed weights differ from the uninterrupted run"))
    passed = 0
    for name, ok, why in checks:
        print(f"{'PASS' if ok else 'FAIL'} {name}{'' if ok else ': ' + why}")
        passed += ok
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(checks) else 0, "tests_passed": passed, "tests_total": len(checks)}, f)


main()
