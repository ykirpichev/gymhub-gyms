"""Grader for streaming_detokenizer. Private: learners see PROBLEM.md, HINTS.md and the starter only.

JSON has no bytes: `vocab` holds lists of byte values. An op is a token id, or "finish".
"""

import codecs
import random
import signal

from gymkit.spec import Problem

LIMIT_S = 10


def _find_stop(text, stop):
    """(end, start) of the first stop string completed, the longest one if several end together."""
    best = None
    for s in stop:
        at = text.find(s)
        if at >= 0 and (best is None or (at + len(s), at) < best):
            best = (at + len(s), at)
    return best


def reference(vocab, stop, ops):
    """Search the unshown text after every op."""
    results, stopped = [], False
    decoder, text, longest = codecs.getincrementaldecoder("utf-8")(errors="replace"), "", max(map(len, stop), default=0)
    for op in ops:
        if stopped:
            results.append("")
            continue
        text += decoder.decode(b"" if op == "finish" else bytes(vocab[op]), op == "finish")
        found = _find_stop(text, stop)
        if found:
            visible, stopped = found[1], True
        elif op == "finish":
            visible = len(text)
        else:
            tail = next((n for n in range(min(longest, len(text)), 0, -1) if any(s.startswith(text[-n:]) for s in stop)), 0)
            visible = len(text) - tail
        results.append(text[:visible])
        text = text[visible:]  # nothing before the visible end can start a stop string
    return [results, stopped]


class _Slow(Exception):
    pass


def call(module, args):
    vocab, stop, ops = args

    def expire(_signum, _frame):
        raise _Slow

    before = signal.signal(signal.SIGALRM, expire)
    signal.setitimer(signal.ITIMER_REAL, LIMIT_S)
    try:
        d = module.StreamingDetokenizer([bytes(v) for v in vocab], stop)
        return [[d.finish() if op == "finish" else d.push(op) for op in ops], d.stopped]
    except _Slow:
        raise AssertionError(f"still running after {LIMIT_S} s: do not rescan the whole reply at every token") from None
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, before)


def compare(got, want, case):
    for i, (a, b) in enumerate(zip(got[0], want[0])):
        if a != b:
            op = case["ops"][i]
            what = "finish()" if op == "finish" else f"push({op}), bytes {bytes(case['vocab'][op])!r}"
            raise AssertionError(f"call {i}, {what}: got {a!r:.120}, expected {b!r:.120}\n  shown before it: {''.join(want[0][:i])[-60:]!r}")
    if got[1] is not want[1]:
        raise AssertionError(f"stopped: got {got[1]!r}, expected {want[1]!r}")


def _case(name, pieces, stop, finish=True, repeat=1):
    pieces = [p.encode() if isinstance(p, str) else p for p in pieces]
    vocab = sorted(set(pieces))
    ops = [vocab.index(p) for p in pieces] * repeat
    return {"_name": name, "vocab": [list(v) for v in vocab], "stop": stop, "ops": ops + (["finish"] if finish else [])}


def functional_cases():
    rng = random.Random(4)
    cases = [
        {"_name": "example", "vocab": [list(v) for v in (b"Hi ", b"\xf0\x9f", b"\x99\x82", b"<", b"b>", b"/s>", b"!")],
         "stop": ["</s>"], "ops": [0, 1, 2, 3, 4, 3, 5, 6, "finish"]},
        _case("no stop strings", ["a", "bc", "", "d"], []),
        _case("a character over four tokens", [b"\xf0", b"\x9f", b"\x99", b"\x82", "ok"], ["zz"]),
        _case("an incomplete character at the end", ["a", b"\xe2\x82"], ["b"]),
        _case("invalid bytes in the middle", ["a", b"\xff", b"\xe2", "b", b"\x82"], []),
        _case("a held prefix is released at the end", ["price ", "<", "/"], ["</s>"]),
        _case("a failed match can restart", ["<", "<", "/", "s", ">", "x"], ["</s>"]),
        _case("overlapping restart", ["a", "a", "b", "a", "a", "a", "c", "!"], ["aaac", "aabb"]),
        _case("the stop string inside one token", ["one END two", "three"], ["END"]),
        _case("a shorter stop completes first", ["x abc", "d"], ["abcd", "bc"]),
        _case("several end together: remove the longest", ["x a", "bc", "d"], ["bc", "abc"]),
        _case("text after the stop in the same token is dropped", ["a\n", "\nb", "c"], ["\n\n"]),
        _case("stop at the very first character", ["#", "a"], ["#"]),
        _case("non-ASCII stop string", ["a", b"\xe3\x80", b"\x82", "b"], ["\u3002"]),
        _case("finish turns broken bytes into a stop", ["a", b"\xe2"], ["\ufffd"]),
        _case("200,000 tokens", ["the ", "cat<", "/", "p>", b"\xc3", b"\xa9", " sat", " <"], ["</s>", "\n\nUser:"], repeat=25_000),
    ]
    for n in range(12):
        text = "".join(rng.choice("abé") for _ in range(60)).encode()
        cuts = sorted(rng.sample(range(1, len(text)), 25))
        pieces = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)])]
        stop = ["".join(rng.choice("abé") for _ in range(rng.randint(3, 6))) for _ in range(3)]
        cases.append(_case(f"random {n}", pieces, stop))
    return cases


def build() -> Problem:
    return Problem(
        slug="streaming_detokenizer", title="Stream text with stop strings", difficulty="hard",
        summary="Turn a stream of byte tokens into text without emitting broken characters or part of a stop string.",
        params=["vocab", "stop", "ops"],
        reference=reference, functional_cases=functional_cases, call=call, compare=compare,
    )
