"""Grader for parallel_tool_calls. Private: learners see PROBLEM.md, HINTS.md and the starter only.

Tools sleep on a virtual clock: when every task waits, time jumps to the next timer.
`args` of the fake tool: name, seconds, then either value or error; cleanup is the time its finally block takes.
"""

import asyncio
import signal

from gymkit.spec import Problem


class _Stuck(Exception):
    pass


class _Selector:
    def __init__(self, inner, loop):
        self._inner, self._loop = inner, loop

    def select(self, timeout=None):
        ready = self._inner.select(0)
        if ready or timeout == 0:
            return ready
        if timeout is None:
            raise _Stuck("deadlock: every task is waiting and no timer is set")
        self._loop.now += timeout
        return ready

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _VirtualLoop(asyncio.SelectorEventLoop):
    now = 0.0

    def __init__(self):
        super().__init__()
        self._selector = _Selector(self._selector, self)

    def time(self):
        return self.now


def _run(run_calls, calls, limit, timeout, cancel_at):
    loop, log, active, peak = _VirtualLoop(), [], set(), [0]

    async def tool(name, seconds, value=None, error=None, cleanup=0.0):
        log.append(["start", name, round(loop.time(), 6)])
        active.add(name)
        peak[0] = max(peak[0], len(active))
        try:
            await asyncio.sleep(seconds)
            if error == "timeout":
                raise TimeoutError("upstream")
            if error:
                raise RuntimeError(error)
            return value
        finally:
            if cleanup:
                await asyncio.sleep(cleanup)
            active.discard(name)

    async def main():
        task = asyncio.ensure_future(run_calls(calls, {"work": tool, "other": tool}, limit, timeout))
        if cancel_at is not None:
            await asyncio.sleep(cancel_at)
            task.cancel()
        try:
            result = await task
        except asyncio.CancelledError:
            result = "CancelledError"
        except ValueError:
            result = "ValueError"
        left = sorted(active)
        ended = round(loop.time(), 6)
        await asyncio.sleep(100)
        return {"result": result, "starts": sorted(log, key=lambda e: (e[2], e[1])), "peak": peak[0],
                "still running at return": left, "ended": ended}

    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(main())
    finally:
        for task in asyncio.all_tasks(loop):
            task.cancel()
        asyncio.set_event_loop(None)
        loop.close()


async def _reference(calls, tools, limit, timeout):
    known = {c["id"]: c for c in calls}
    state = {}

    def visit(i):
        if state.get(i) == 1 or i not in known or known[i]["tool"] not in tools:
            raise ValueError(i)
        if i not in state:
            state[i] = 1
            for d in known[i]["after"]:
                visit(d)
            state[i] = 2

    for i in known:
        visit(i)
    results, tasks, wake = {}, {}, asyncio.Event()

    async def one(c):
        inner = asyncio.ensure_future(tools[c["tool"]](**c["args"]))
        try:
            done, _ = await asyncio.wait({inner}, timeout=timeout)
            if not done:
                results[c["id"]] = {"id": c["id"], "status": "timeout"}
            elif inner.exception():
                e = inner.exception()
                results[c["id"]] = {"id": c["id"], "status": "error", "error": f"{type(e).__name__}: {e}"}
            else:
                results[c["id"]] = {"id": c["id"], "status": "ok", "output": inner.result()}
        finally:
            if not inner.done():
                inner.cancel()
                await asyncio.wait({inner})
            wake.set()

    try:
        while len(results) < len(calls):
            wake.clear()
            moved = True
            while moved:
                moved = False
                for c in calls:
                    if c["id"] in results or c["id"] in tasks:
                        continue
                    if any(d in results and results[d]["status"] != "ok" for d in c["after"]):
                        results[c["id"]] = {"id": c["id"], "status": "skipped"}
                        moved = True
            for c in calls:
                busy = sum(not t.done() and i not in results for i, t in tasks.items())
                if busy < limit and c["id"] not in results and c["id"] not in tasks and all(d in results for d in c["after"]):
                    tasks[c["id"]] = asyncio.ensure_future(one(c))
            if len(results) < len(calls):
                await wake.wait()
    finally:
        for t in tasks.values():
            t.cancel()
        await asyncio.gather(*tasks.values(), return_exceptions=True)
    return [results[c["id"]] for c in calls]


def reference(calls, limit, timeout, cancel_at):
    return _run(_reference, calls, limit, timeout, cancel_at)


def call(module, args):
    def stop(_signum, _frame):
        raise AssertionError("still running after 10 s: the loop never waits, or it blocks the event loop")

    before = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, 10)
    try:
        return _run(module.run_calls, *args)
    except _Stuck as e:
        raise AssertionError(str(e)) from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def compare(got, want, case):
    if got["result"] != want["result"]:
        raise AssertionError(f"result:\n  got      {got['result']!r:.600}\n  expected {want['result']!r:.600}")
    if got["peak"] > case["limit"]:
        raise AssertionError(f"{got['peak']} tools ran at once, the limit is {case['limit']}")
    if got["starts"] != want["starts"]:
        raise AssertionError(f"starts [_, name, time]:\n  got      {got['starts']}\n  expected {want['starts']}")
    if got["still running at return"]:
        raise AssertionError(f"tools still running when run_calls ended: {got['still running at return']}")
    if abs(got["ended"] - want["ended"]) > 1e-6:
        raise AssertionError(f"ended at {got['ended']} s, expected {want['ended']} s")


def _c(name, seconds, *after, tool="work", **more):
    return {"id": name, "tool": tool, "args": {"name": name, "seconds": seconds, **more}, "after": list(after)}


def _case(name, calls, limit=2, timeout=10.0, cancel_at=None):
    return {"_name": name, "calls": calls, "limit": limit, "timeout": timeout, "cancel_at": cancel_at}


def functional_cases():
    return [
        _case("example", [_c("a", 1.0, value="x"), _c("b", 2.0, value="y"), _c("c", 0.5, "a", "b", value="z")], timeout=5.0),
        _case("no calls", []),
        _case("limit 1 runs in input order", [_c("a", 3.0), _c("b", 1.0), _c("c", 2.0)], limit=1),
        _case("a slow call does not hold back the rest", [_c("slow", 9.0), _c("a", 1.0), _c("b", 1.5), _c("c", 1.25), _c("d", 1.0)]),
        _case("results follow input order", [_c("z", 3.0, value=3), _c("a", 1.0, value=1), _c("m", 2.0, value=2)], limit=3),
        _case("the first ready call in the list goes first",
              [_c("late", 1.0, "x"), _c("x", 1.0), _c("y", 4.0), _c("p", 1.0), _c("q", 1.5)], limit=2),
        _case("a dependency listed later", [_c("b", 1.0, "a"), _c("a", 2.0)], limit=1),
        _case("errors skip dependents, and theirs", [_c("d", 1.0, "c"), _c("a", 1.0, error="boom"), _c("b", 3.0), _c("c", 1.0, "a", "b"), _c("e", 1.0, "b")]),
        _case("a skip frees the turn of a later call", [_c("a", 1.0, error="x"), _c("b", 1.0, "a"), _c("c", 1.0, "b"), _c("d", 2.0)], limit=1),
        _case("timeout is per run, not per queue time", [_c("a", 3.0), _c("b", 3.0), _c("c", 3.0)], limit=1, timeout=4.0),
        _case("a timed-out call skips its dependents", [_c("a", 6.0), _c("b", 1.0), _c("c", 1.0, "a")], timeout=5.0),
        _case("the tool's own TimeoutError is an error", [_c("a", 1.0, error="timeout"), _c("b", 1.0, "a")]),
        _case("a returned None is ok", [_c("a", 1.0), _c("b", 1.0, "a", value={"k": [1]})]),
        _case("cancelled: tools clean up first", [_c("a", 9.0, cleanup=0.5), _c("b", 9.0, cleanup=1.0), _c("c", 1.0)], cancel_at=2.0),
        _case("unknown tool: nothing starts", [_c("a", 1.0), _c("b", 1.0, tool="rm")]),
        _case("unknown dependency: nothing starts", [_c("a", 1.0), _c("b", 1.0, "zzz")]),
        _case("cycle: nothing starts", [_c("a", 1.0), _c("b", 1.0, "d"), _c("c", 1.0, "b"), _c("d", 1.0, "c")]),
        _case("a call that waits for itself", [_c("a", 1.0, "a")]),
        _case("twenty calls, limit 4", [_c(f"t{i}", 1.0 + (i * 7 % 20) / 16, *([f"t{i - 5}"] if i % 3 == 2 and i > 5 else []), value=i)
                                       for i in range(20)], limit=4),
    ]


def build() -> Problem:
    return Problem(
        slug="parallel_tool_calls", title="Run tool calls concurrently", difficulty="hard",
        summary="Schedule dependent async tool calls with a concurrency limit, timeouts and clean cancellation.",
        params=["calls", "limit", "timeout", "cancel_at"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
