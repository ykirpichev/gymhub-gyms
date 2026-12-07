"""Root harness for checkout_ledger (a team task): never imports /app. Runs each scenario of driver.py as
uid 65534 in its own process with a timeout, compares the observations with the verifier's reference
(reference.py, imported here as root only) and writes /logs/verifier/reward.json:

    part_<id>  1 when every check of that part passes (its own module, through its contract)
    system     1 when every part passes and whole days replay correctly through the verifier's checkout
               and a flaky gateway (not run while a part fails: fail fast)
    reward     0.2 per part + 0.2 for the system
"""
import json
import subprocess
import sys

sys.path.insert(0, "/tests")
import carts  # noqa: E402
import reference as ref  # noqa: E402

SEEDS = "5,17,23"


def _expect(fn, *args):
    try:
        return fn(*args)
    except ValueError:
        return "ValueError"


def money_parse_ok(r):
    return r["out"] == [_expect(ref.parse, t) for t in json.loads(DRIVER_CONSTANTS["PARSE"])]


def pricing_ok(r):
    want = [ref.price(lines, coupon) for lines, coupon in json.loads(DRIVER_CONSTANTS["PRICING"])]
    bad = [str(i) for i, (got, exp) in enumerate(zip(r["out"], want)) if got != exp]
    return [f"cart {', '.join(bad)} priced differently from POLICY.md"] if bad or len(r["out"]) != len(want) else []


def capture_ok(r):
    one = {"charge-o1": 1234}
    problems = []
    for case in ("ok", "before", "after", "mixed", "again"):
        if r[case]["records"] != one:
            problems.append(f"{case}: gateway holds {r[case]['records']}")
        if r[case]["charges"] > 4:
            problems.append(f"{case}: {r[case]['charges']} charge calls")
    if r["again"]["result"] != ["charge-o1", "charge-o1"]:
        problems.append("capturing an order twice")
    if r["lost"]["result"] != "Timeout" or r["lost"]["records"] or r["lost"]["charges"] != 4:
        problems.append("four lost tries must end in Timeout after exactly 4 tries")
    return problems


def refund_ok(r):
    return r == {"first": "refund-o2-1", "second": "refund-o2-2", "over": "ValueError", "zero": "ValueError",
                 "records": {"charge-o2": 1000, "refund-o2-1": 400, "refund-o2-2": 600}}


def ledger_ok(r):
    orders, refunds = json.loads(DRIVER_CONSTANTS["ORDERS"]), json.loads(DRIVER_CONSTANTS["REFUNDS"])
    sales = [sorted(list(p) for p in ref.sale(o)) for o in orders]
    backs = [sorted(list(p) for p in ref.refund(orders[i], c)) for i, c in refunds]
    postings = [p for s in sales for p in s] + [p for b in backs for p in b]
    problems = []
    if r["sales"] != sales:
        problems.append("sale postings")
    if r["refunds"] != backs:
        problems.append("refund postings")
    if r["balances"] != ref.balances(postings):
        problems.append("balances")
    return problems


def system_ok(r):
    problems = []
    for run in r["runs"]:
        seed = run["seed"]
        if run["error"]:
            problems.append(f"day {seed}: {run['error']}")
            continue
        day = carts.day(seed)
        want_orders, records, postings = [], {}, []
        for order in day:
            priced = ref.price(order["lines"], order["coupon"])
            if priced["total"] > 0:
                records[f"charge-{order['id']}"] = priced["total"]
            postings += ref.sale(priced)
            refunded = 0
            for n, (num, den) in enumerate(order["refunds"], start=1):
                cents = max(1, priced["total"] * num // den)
                if priced["total"] <= 0 or refunded + cents > priced["total"]:
                    break
                records[f"refund-{order['id']}-{n}"] = cents
                refunded += cents
                postings += ref.refund(priced, cents)
            want_orders.append({"id": order["id"], **{k: priced[k] for k in ("goods", "tax", "shipping", "total")}, "refunded": refunded})
        if run["orders"] != want_orders:
            problems.append(f"day {seed}: orders priced or refunded differently")
        if run["records"] != records:
            extra = sorted(set(run["records"]) - set(records))
            problems.append(f"day {seed}: the gateway's records differ" + (f" (extra: {', '.join(extra[:3])})" if extra else ""))
        balances = ref.balances(postings)
        if run["balances"] != balances:
            problems.append(f"day {seed}: the ledger does not balance with the gateway")
        if sum(run["balances"].values()) != 0:
            problems.append(f"day {seed}: the trial balance is off by {sum(run['balances'].values())} cents")
    return sorted(set(problems))


PARTS = {
    "money": {
        "money_parse": money_parse_ok,
        "money_fmt": lambda r: r["out"] == [ref.fmt(c) for c in json.loads(DRIVER_CONSTANTS["FMT"])],
        "money_allocate": lambda r: r["out"] == [_expect(ref.allocate, c, w) for c, w in json.loads(DRIVER_CONSTANTS["ALLOCATE"])],
    },
    "pricing": {"pricing_cases": pricing_ok},
    "payments": {"payments_capture": capture_ok, "payments_refund": refund_ok},
    "ledger": {"ledger_cases": ledger_ok},
}


def _constants():
    """The driver's fixed inputs, read as data (the harness never runs the driver's code as root)."""
    import ast

    tree = ast.parse(open("/tests/driver.py").read())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "") in (
                "PARSE", "FMT", "ALLOCATE", "ORDERS", "REFUNDS", "PRICING"):
            out[node.targets[0].id] = json.dumps(_literal(node.value))
    return out


def _literal(node):
    """ast.literal_eval, plus the driver's L(...) line helper and list * int."""
    import ast

    if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "L":
        args = [_literal(a) for a in node.args] + [False] * (5 - len(node.args))
        return dict(zip(("sku", "qty", "unit", "category", "multibuy"), args))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        return _literal(node.left) * _literal(node.right)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal(node.left) + _literal(node.right)
    if isinstance(node, ast.List):
        return [_literal(e) for e in node.elts]
    return ast.literal_eval(node)


DRIVER_CONSTANTS = _constants()


def run(name, *args, timeout=15):
    proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                           "timeout", "-s", "KILL", str(timeout), "python3", "-I", "/tmp/shop/driver.py", name, *args],
                          capture_output=True, text=True, timeout=timeout + 5, cwd="/tmp",
                          env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
    return json.loads(proc.stdout.strip().splitlines()[-1]), proc


def check(name, ok_fn, *args, timeout=15):
    try:
        result, proc = run(name, *args, timeout=timeout)
        verdict = ok_fn(result)
        ok = verdict is True or verdict == []
        why = "" if ok else (f": {'; '.join(verdict)}" if isinstance(verdict, list) else "")
    except subprocess.TimeoutExpired:
        ok, why = False, f": still running after {timeout} s"
    except (IndexError, ValueError, KeyError, TypeError) as exc:
        ok, why = False, f": no usable result ({type(exc).__name__})"
    print(f"{'PASS' if ok else 'FAIL'} {name}{why}")
    return ok


def main():
    scores = {}
    for part, checks in PARTS.items():
        scores[f"part_{part}"] = int(all([check(name, fn) for name, fn in checks.items()]))
    if all(scores.values()):
        scores["system"] = int(check("system", system_ok, SEEDS, timeout=60))
    else:
        print("SKIP system: a part still fails")
        scores["system"] = 0
    scores["reward"] = round(0.2 * sum(scores.values()), 4)
    print(json.dumps(scores))
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump(scores, f)


main()
