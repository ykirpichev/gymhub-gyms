"""Root harness for sse-stream-parser: never imports /app. Builds streams, splits them into random chunks,
has driver.py (uid 65534) parse them, compares with the whole-stream reference below and writes
/logs/verifier/reward.json."""
import base64
import json
import random
import re
import subprocess


def reference(raw: bytes):
    text = raw.decode("utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    parts = re.split(r"\r\n|\r|\n", text)
    lines = parts[:-1]  # the last part has no line ending: discarded
    events, data, etype, last_id = [], [], None, None
    for line in lines:
        if line == "":
            if data:
                events.append({"event": etype or "message", "data": "\n".join(data), "id": last_id})
            data, etype = [], None
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            data.append(value)
        elif field == "event":
            etype = value
        elif field == "id" and "\0" not in value:
            last_id = value
    return events


TEXTS = ["Hello", " world", "café", "日本語", "\U0001f680\U0001f525", "def f():", "    return 1",
         '{"token": "ü"}', "", "  two leading spaces", "colon: inside", "العربية",
         "tab\there", "[DONE]", "\U0001f9d1‍\U0001f4bb"]


def random_stream(rng):
    nl = lambda: rng.choice(["\n", "\r\n", "\r"]) if rng.random() < 0.6 else "\n"  # noqa: E731
    out = "﻿" if rng.random() < 0.2 else ""
    for _ in range(rng.randint(1, 25)):
        r = rng.random()
        if r < 0.1:
            out += ":" + rng.choice(["", " keep-alive", " ping \U0001f493"]) + nl()
            continue
        if r < 0.15:
            out += nl()  # stray blank line
            continue
        if rng.random() < 0.3:
            out += "event:" + rng.choice([" delta", "done", " error", "  spaced"]) + nl()
        if rng.random() < 0.25:
            out += "id:" + rng.choice([" 1", "42", " aé", " bad\0id", ""]) + nl()
        if rng.random() < 0.1:
            out += rng.choice(["retry: 3000", "data", "unknown: x", "data:"]) + nl()
        for _ in range(rng.choice([0, 1, 1, 1, 2, 3])):
            out += "data" + rng.choice([": ", ":", ":  "]) + rng.choice(TEXTS) + nl()
        out += nl()
    if rng.random() < 0.3:
        out += "data: unterminated" + rng.choice(["", nl()])
    return out.encode("utf-8")


def split(rng, raw, how):
    if how == "bytes":
        return [raw[i:i + 1] for i in range(len(raw))]
    if how == "whole":
        return [raw]
    cuts = sorted(rng.sample(range(1, len(raw)), min(len(raw) - 1, rng.randint(1, max(1, len(raw) // 3))))) if len(raw) > 1 else []
    pieces, prev = [], 0
    for c in cuts + [len(raw)]:
        pieces.append(raw[prev:c])
        prev = c
        if rng.random() < 0.05:
            pieces.append(b"")
    return pieces


FIXED = [
    ("emoji_split", b"data: \xf0\x9f\x9a\x80 go\n\n", [b"data: \xf0\x9f", b"\x9a\x80 go\n\n"]),
    ("line_split", b"data: Hello wor", [b"data: Hel", b"lo wor"]),
    ("event_across_chunks", b"data: a\n\ndata: b\n\n", [b"data: a\n", b"\ndata: b", b"\n\n"]),
    ("crlf_split", b"data: x\r\n\r\ndata: y\r\n\r\n", [b"data: x\r", b"\n\r", b"\ndata: y\r\n\r\n"]),
    ("cr_only", b"data: x\r\rdata: y\r\r", [b"data: x\r", b"\rdata: y\r\r"]),
    ("one_space_removed", b"data:    indented\n\n", [b"data:    indented\n\n"]),
    ("id_persists", b"id: 7\ndata: a\n\ndata: b\n\n", [b"id: 7\ndata: a\n\ndata: b\n\n"]),
    ("multiline_data", b"data: line1\ndata:\ndata: line3\n\n", [b"data: line1\nda", b"ta:\ndata: line3\n\n"]),
    ("bom_split", "﻿data: x\n\n".encode(), ["﻿data: x\n\n".encode()[:2], "﻿data: x\n\n".encode()[2:]]),
    ("unterminated_dropped", b"data: a\n\ndata: b\n", [b"data: a\n\ndata: b\n"]),
]


def main():
    rng = random.Random()  # unseeded: fresh streams and chunk splits every verification
    cases = [(name, raw, chunks) for name, raw, chunks in FIXED]
    for i in range(40):
        raw = random_stream(rng)
        cases.append((f"random_{i}", raw, split(rng, raw, "bytes" if i % 8 == 0 else "whole" if i % 8 == 1 else "random")))
    stdin = "".join(json.dumps([base64.b64encode(c).decode() for c in chunks]) + "\n" for _, _, chunks in cases)
    try:
        proc = subprocess.run(["setpriv", "--reuid=65534", "--regid=65534", "--clear-groups", "--no-new-privs",
                               "timeout", "-s", "KILL", "30", "python3", "-I", "/tmp/driver.py"], input=stdin,
                              capture_output=True, text=True, timeout=35, cwd="/tmp",
                              env={"PATH": "/usr/local/bin:/usr/bin:/bin", "PYTHONDONTWRITEBYTECODE": "1"})
        answers, stderr = proc.stdout.splitlines(), proc.stderr
    except subprocess.TimeoutExpired:
        answers, stderr = [], "timed out"
    passed = 0
    for i, (name, raw, chunks) in enumerate(cases):
        want = reference(raw)
        try:
            got = json.loads(answers[i])
        except (IndexError, ValueError):
            got = "no answer"
        ok = got == want
        print(f"{'PASS' if ok else 'FAIL'} {name}" + ("" if ok else
              f"\n  stream {raw[:300]!r}\n  chunks {len(chunks)}\n  expected {json.dumps(want)[:400]}\n  got      {json.dumps(got)[:400]}"))
        passed += ok
    if passed < len(cases) and stderr:
        print(stderr[-1000:])
    with open("/logs/verifier/reward.json", "w") as f:
        json.dump({"reward": 1 if passed == len(cases) else 0, "tests_passed": passed, "tests_total": len(cases)}, f)


main()
