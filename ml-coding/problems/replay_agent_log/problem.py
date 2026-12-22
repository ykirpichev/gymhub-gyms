"""Grader for replay_agent_log. Private: learners see PROBLEM.md, HINTS.md and the starter only.

A case is a script of model responses. The grader runs it once without a crash, then once for every
crash point, resuming until the run ends.
"""

import copy

from gymkit.spec import Problem


class _Killed(BaseException):
    pass


class _World:
    def __init__(self, script, idempotent, kills):
        self.script, self.idempotent, self.kills = script, idempotent, set(kills)
        self.points, self.log, self.effects, self.asked, self.done = 0, [], [], [], {}

    def point(self):
        self.points += 1
        if self.points in self.kills:
            raise _Killed

    def append(self, event):
        self.point()
        self.log.append(copy.deepcopy(event))
        self.point()

    def model(self, history):
        want = [e for e in self.log if e.get("kind") in ("model", "result")]
        n = sum(e.get("kind") == "model" for e in history)
        self.asked.append(n)
        if history != want:
            raise AssertionError(f"model() call {len(self.asked)} got a history that differs from the saved events:\n"
                                 f"  got      {history!r:.400}\n  expected {want!r:.400}")
        if n >= len(self.script):
            raise AssertionError("the model was asked again after its final response")
        response = copy.deepcopy(self.script[n])
        if response.get("args", {}).get("amount") == "outcome":  # a script step that depends on the last result
            response["args"]["amount"] = 1 if history[-1]["ok"] else 2
        return response

    def tool(self, name):
        def fn(key, amount=0, fail=False):
            if self.idempotent[name] and key in self.done:
                return self.done[key]
            self.point()
            self.effects.append([name, key, amount])
            self.point()
            if fail:
                raise RuntimeError(f"{name} refused")
            self.done[key] = f"{name}:{amount}"
            return self.done[key]
        return fn

    def tools(self):
        return {name: {"fn": self.tool(name), "idempotent": flag} for name, flag in self.idempotent.items()}


def _drive(run_agent, script, idempotent, kills):
    world = _World(script, idempotent, kills)
    for _ in range(len(kills) + 1):
        try:
            answer = run_agent(copy.deepcopy(world.log), world.append, world.model, world.tools())
            break
        except _Killed:
            continue
    else:
        raise AssertionError("the run did not end")
    return {"answer": answer, "log": world.log, "effects": world.effects, "model calls": world.asked}, world.points


def _reference(log, append, model, tools):
    log = list(log)

    def save(e):
        append(e)
        log.append(e)

    while True:
        last = log[-1] if log else {"kind": "result", "n": -1}
        if last["kind"] == "result":
            save({"kind": "model", "n": last["n"] + 1, "response": model([e for e in log if e["kind"] != "started"])})
            continue
        n = last["n"]
        response = next(e["response"] for e in log if e["kind"] == "model" and e["n"] == n)
        if response["type"] == "final":
            return response["answer"]
        tool = tools[response["tool"]]
        if last["kind"] == "started" and not tool["idempotent"]:
            save({"kind": "result", "n": n, "ok": False, "error": "unknown outcome: interrupted"})
            continue
        save({"kind": "started", "n": n})
        try:
            out = {"ok": True, "output": tool["fn"](f"call-{n}", **response["args"])}
        except Exception as e:
            out = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        save({"kind": "result", "n": n, **out})


def _plans(script, idempotent, double):
    _, points = _drive(_reference, script, idempotent, [])
    plans = [[]] + [[k] for k in range(1, points + 1)]
    if double:
        plans += [[k, k + j] for k in range(1, points + 1) for j in (1, 2, 3)]
    return plans


def reference(script, idempotent, double):
    return [[plan, _drive(_reference, script, idempotent, plan)[0]] for plan in _plans(script, idempotent, double)]


def call(module, args):
    script, idempotent, double = args
    out = []
    for plan in _plans(script, idempotent, double):
        try:
            out.append([plan, _drive(module.run_agent, script, idempotent, plan)[0]])
        except Exception as e:  # keep the crash point in the message
            raise AssertionError(f"{_where(plan, script, idempotent)}: {type(e).__name__}: {e}") from e
    return out


def _where(plan, script, idempotent):
    if not plan:
        return "without a crash"
    world = _World(script, idempotent, plan[:1])
    try:
        _reference([], world.append, world.model, world.tools())
    except _Killed:
        pass
    saved = ", ".join(f"{e['kind']} {e['n']}" for e in world.log) or "nothing"
    acted = ", ".join(e[1] for e in world.effects) or "nothing"
    return f"killed {'twice, first ' if len(plan) > 1 else ''}with [{saved}] saved and effects of [{acted}]"


def compare(got, want, case):
    for (plan, a), (_, b) in zip(got, want, strict=True):
        for key in ("effects", "log", "model calls", "answer"):
            if a[key] != b[key]:
                raise AssertionError(f"{_where(plan, case['script'], case['idempotent'])}, {key}:\n"
                                     f"  got      {a[key]!r:.700}\n  expected {b[key]!r:.700}")


def _t(tool, **args):
    return {"type": "tool", "tool": tool, "args": args}


def functional_cases():
    flags = {"charge": False, "lookup": True}
    final = {"type": "final", "answer": "done"}
    return [
        {"_name": "example", "script": [_t("charge", amount=5), final], "idempotent": flags, "double": False},
        {"_name": "answer at once", "script": [{"type": "final", "answer": None}], "idempotent": flags, "double": False},
        {"_name": "an idempotent tool runs again", "script": [_t("lookup", amount=1), final], "idempotent": flags, "double": False},
        {"_name": "a tool that raises", "script": [_t("charge", amount=2, fail=True), _t("lookup", fail=True), final],
         "idempotent": flags, "double": False},
        {"_name": "the next step depends on the outcome",
         "script": [_t("charge", amount=3), _t("lookup", amount="outcome"), _t("charge", amount="outcome"), final],
         "idempotent": flags, "double": False},
        {"_name": "killed twice", "script": [_t("lookup", amount=1), _t("charge", amount=2), _t("lookup", amount=3), final],
         "idempotent": flags, "double": True},
    ]


def build() -> Problem:
    return Problem(
        slug="replay_agent_log", title="Resume an agent after a crash", difficulty="hard",
        summary="Rebuild an agent run from its event log without repeating a payment or a model call.",
        params=["script", "idempotent", "double"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
