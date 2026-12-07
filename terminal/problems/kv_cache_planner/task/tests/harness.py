"""Root harness for kv-cache-planner: never imports /app. Sends configs to driver.py (uid 65534),
compares with the exact reference below and writes /logs/verifier/reward.json. Cases whose exact answer
sits within 1e-6 of an integer boundary are skipped, so float arithmetic is never penalized."""
import json
import random
import subprocess
from fractions import Fraction

BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": Fraction(1, 2)}


def exact(c):
    cfg = c["cfg"]
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads") or heads
    hd = cfg.get("head_dim") or cfg["hidden_size"] // heads
    usable = (Fraction(str(c["gpu_mem_gib"])) * 2 ** 30 * (1 - Fraction(str(c["reserve_frac"])))
              - cfg["num_params"] * BYTES[c["weight_dtype"]])
    per_seq = 2 * cfg["num_hidden_layers"] * kv * hd * BYTES[c["kv_dtype"]] * (-(-c["context_len"] // 16) * 16)
    return usable / per_seq


def answer(q):
    return max(0, int(q // 1))


def mk(name, cfg, gib, ctx, w="bf16", kv="bf16", reserve=0.1):
    return {"name": name, "cfg": cfg, "gpu_mem_gib": gib, "context_len": ctx, "weight_dtype": w, "kv_dtype": kv,
            "reserve_frac": reserve}


DENSE = {"num_hidden_layers": 32, "hidden_size": 4096, "num_attention_heads": 32, "num_params": 8030000000}
GQA = dict(DENSE, num_key_value_heads=8)
WIDE = {"num_hidden_layers": 28, "hidden_size": 3072, "num_attention_heads": 16, "num_key_value_heads": 16,
        "head_dim": 256, "num_params": 8540000000}


def cases(rng):
    yield mk("dense_80gib_8k", DENSE, 80, 8192)
    yield mk("gqa_80gib_8k", GQA, 80, 8192)
    yield mk("head_dim_override", WIDE, 80, 4096)
    yield mk("gib_not_gb", GQA, 24, 2048)
    yield mk("block_rounding", GQA, 48, 1000)
    yield mk("block_rounding_small", GQA, 40, 17)
    yield mk("null_kv_heads", dict(DENSE, num_key_value_heads=None, head_dim=None), 80, 4096)
    yield mk("weights_do_not_fit", dict(DENSE, num_params=70_000_000_000), 80, 4096)
    yield mk("fp8_kv_int4_weights", dict(GQA, num_params=70_600_000_000, num_hidden_layers=80, hidden_size=8192,
                                          num_attention_heads=64), 80, 32768, "int4", "fp8")
    yield mk("fp32_everything", DENSE, 40, 512, "fp32", "fp32", 0.05)
    made = 0
    while made < 40:
        heads = rng.choice([8, 12, 16, 24, 32, 40, 48, 64, 96, 128])
        cfg = {"num_hidden_layers": rng.choice([12, 16, 24, 28, 32, 40, 48, 60, 64, 80, 94, 126]),
               "hidden_size": heads * rng.choice([64, 80, 96, 128, 160]),
               "num_attention_heads": heads,
               "num_params": rng.randint(1, 120) * 10 ** 9 + rng.randint(0, 10 ** 9)}
        if rng.random() < 0.7:
            cfg["num_key_value_heads"] = rng.choice([h for h in (1, 2, 4, 8, 16) if heads % h == 0])
        if rng.random() < 0.25:
            cfg["head_dim"] = rng.choice([64, 128, 192, 256])
        c = mk(f"random_{made}", cfg, rng.choice([16, 24, 40, 48, 64, 80, 94, 96, 141, 192]),
               rng.choice([rng.randint(1, 200000), 4096, 8192, 32768, 131072]),
               rng.choice(list(BYTES)), rng.choice(["bf16", "fp16", "fp8", "int8", "fp32"]),
               rng.choice([0.0, 0.05, 0.1, 0.1, 0.15, 0.2]))
        q = exact(c)
        if q > 0 and abs(q - round(q)) < Fraction(1, 10 ** 6):
            continue
        made += 1
        yield c


def main():
    all_cases = list(cases(random.Random()))  # unseeded: fresh hidden configs every verification
    stdin = "".join(json.dumps({k: v for k, v in c.items() if k != "name"}) + "\n" for c in all_cases)
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                                   "timeout", "-s", "KILL", "30",
                               "python3", "-I", "/tmp/driver.py"], input=stdin, capture_output=True, text=True,
                              timeout=30 + 5, cwd="/tmp", env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        answers, stderr = proc.stdout.splitlines(), proc.stderr
    except subprocess.TimeoutExpired:
        answers, stderr = [], "timed out after 30 s"
    passed = 0
    for i, c in enumerate(all_cases):
        want = answer(exact(c))
        try:
            got = json.loads(answers[i])
        except (IndexError, ValueError):
            got = "no answer"
        ok = got == want and type(got) is int
        detail = "" if ok else f": expected {want}, got {got!r}" + (f" for {json.dumps(c)}" if c["name"].startswith("random") else "")
        print(f"{'PASS' if ok else 'FAIL'} {c['name']}{detail}")
        passed += ok
    if passed < len(all_cases) and stderr:
        print(stderr[-1500:])
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(all_cases) else 0, "tests_passed": passed,
                   "tests_total": len(all_cases)}, f)


main()
