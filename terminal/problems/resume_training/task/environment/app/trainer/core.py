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

    def state_dict(self):
        return {"w": self.w, "epoch": self.epoch}

    def load_state_dict(self, state):
        self.w = list(state["w"])
        self.epoch = state["epoch"]
        self.step = self.epoch * (self.cfg["n"] // self.cfg["batch_size"])
