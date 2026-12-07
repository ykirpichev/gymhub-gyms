"""Runs as uid 65534: the only process that imports the participant's code. Runs one scenario (argv[1])
and prints one JSON line of observations. The gateway and the checkout flow are the verifier's own copies
(/tmp/shop), never the workspace's: the verifier's gateway is installed as shop.gateway before the team's
modules are imported, so their `except Timeout` catches its timeouts."""
import importlib.util
import json
import sys

sys.path.insert(0, "/app")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


import shop  # noqa: E402  (the team's package)

gateway = _load("shop.gateway", "/tmp/shop/gateway.py")
shop.gateway = gateway
from shop import ledger, money, payments, pricing  # noqa: E402

checkout = _load("verifier_checkout", "/tmp/shop/checkout.py")
carts = _load("verifier_carts", "/tmp/shop/carts.py")


def _try(fn, *args):
    try:
        return fn(*args)
    except ValueError:
        return "ValueError"
    except gateway.Timeout:
        return "Timeout"


# --- part: money --------------------------------------------------------------------------------
PARSE = ["12.3", "12.30", "0.05", "7", "-1.50", "1,234.50", "0.29", "19.99", "1.005", "", "abc", "1.2.3", "1000000.01"]
FMT = [1230, 5, -150, 123450, 0, -5, 100000001, 29]
ALLOCATE = [[100, [1, 1, 1]], [-100, [1, 1, 1]], [10, [3, 0, 7]], [1, [1, 1]], [5, [0, 0, 1]], [999, [7, 11, 13]],
            [7, [0, 0]], [0, [2, 3]], [101, [50, 50]], [-7, [2, 1, 1]]]


def money_parse():
    return {"out": [_try(money.parse, text) for text in PARSE]}


def money_fmt():
    return {"out": [money.fmt(c) for c in FMT]}


def money_allocate():
    return {"out": [_try(money.allocate, cents, weights) for cents, weights in ALLOCATE]}


# --- part: pricing ------------------------------------------------------------------------------
def L(sku, qty, unit, category, multibuy=False):
    return {"sku": sku, "qty": qty, "unit": unit, "category": category, "multibuy": multibuy}


PRICING = [
    [[L("apple", 7, 99, "food", True)], 0],                                   # 3 for 2, twice
    [[L("lamp", 2, 1999, "standard"), L("gift50", 1, 5000, "gift_card")], 25],  # no coupon on gift cards
    [[L("tea", 3, 250, "food", True), L("mug", 1, 1250, "standard")], 50],      # coupon after 3 for 2
    [[L("mug", 1, 5, "standard")] * 1 + [L("cable", 1, 5, "standard")], 50],   # half to even: 2.5 -> 2
    [[L("cable", 7, 5, "standard")], 10],                                     # 3.5 -> 4
    [[L("poster", 1, 1003, "art"), L("bread", 1, 110, "food")], 0],             # per-line tax, half up; unknown = 20 %
    [[L("lamp", 1, 5500, "standard")], 10],                                   # 49.50 after coupon: shipping
    [[L("novel", 3, 1999, "books", True)], 0],                                # goods 39.98: shipping
    [[], 25],                                                                 # empty order: nothing at all
    [[L("gift25", 2, 2500, "gift_card")], 0],                                 # goods 50.00 exactly: free shipping
]


def pricing_cases():
    return {"out": [pricing.price([dict(l) for l in lines], coupon) for lines, coupon in PRICING]}


# --- part: payments -----------------------------------------------------------------------------
def _pay(script, cents=1234, again=False):
    gw = gateway.Gateway(script=script)
    result = _try(payments.capture, gw, "o1", cents)
    if again:
        result = [result, _try(payments.capture, gw, "o1", cents)]
    return {"result": result, "records": gw.records, "charges": sum(1 for c in gw.calls if c[0] == "charge")}


def payments_capture():
    return {"ok": _pay(["ok"]), "before": _pay(["before", "ok"]), "after": _pay(["after"]),
            "mixed": _pay(["before", "after"]), "again": _pay(["ok"], again=True),
            "lost": _pay(["before", "before", "before", "before"])}


def payments_refund():
    out = {}
    gw = gateway.Gateway(script=["ok", "after", "before", "ok"])
    payments.capture(gw, "o2", 1000)
    out["first"] = _try(payments.refund, gw, "o2", 1, 400, 1000, 0)
    out["second"] = _try(payments.refund, gw, "o2", 2, 600, 1000, 400)
    out["over"] = _try(payments.refund, gw, "o2", 3, 1, 1000, 1000)
    out["zero"] = _try(payments.refund, gw, "o2", 3, 0, 1000, 0)
    out["records"] = gw.records
    return out


# --- part: ledger -------------------------------------------------------------------------------
ORDERS = [{"goods": 7597, "tax": 255, "shipping": 0, "total": 7852}, {"goods": 1000, "tax": 200, "shipping": 499, "total": 1699},
          {"goods": 2500, "tax": 0, "shipping": 499, "total": 2999}, {"goods": 1, "tax": 0, "shipping": 0, "total": 1}]
REFUNDS = [[0, 3926], [1, 1699], [1, 100], [1, 1], [2, 2999], [2, 7], [3, 1], [0, 1]]


def ledger_cases():
    sales = [sorted(ledger.sale(dict(o))) for o in ORDERS]
    refunds = [sorted(ledger.refund(dict(ORDERS[i]), cents)) for i, cents in REFUNDS]
    postings = [p for s in sales for p in s] + [p for r in refunds for p in r]
    return {"sales": sales, "refunds": refunds, "balances": ledger.balances(postings)}


# --- the whole day ------------------------------------------------------------------------------
def system(seeds):
    runs = []
    for seed in (int(s) for s in seeds.split(",")):
        gw = gateway.Gateway(seed=seed * 7 + 1, flaky=0.3)
        try:
            day = checkout.run(gw, carts.day(seed))
            error = ""
        except Exception as exc:  # noqa: BLE001
            day, error = {"orders": [], "balances": {}}, f"{type(exc).__name__}: {exc}"[:200]
        runs.append({"seed": seed, "orders": day["orders"], "balances": day["balances"], "records": gw.records,
                     "calls": len(gw.calls), "error": error})
    return {"runs": runs}


if __name__ == "__main__":
    name, *args = sys.argv[1:]
    print(json.dumps(globals()[name](*args)))
