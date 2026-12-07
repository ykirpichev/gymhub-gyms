#!/bin/bash
# Wrong: right parser, but close() dispatches the unterminated last event (rule 7 says discard it).
set -e
cat > /app/llmclient/sse.py <<'PY'
"""Server-sent events parser for streamed completions (see STREAMING.md)."""
import codecs


class SSEParser:
    def __init__(self):
        self._decoder = codecs.getincrementaldecoder("utf-8")()
        self._buf = ""
        self._started = False
        self._after_cr = False
        self._data = []
        self._event = None
        self._id = None

    def feed(self, chunk: bytes) -> list:
        text = self._decoder.decode(chunk)
        if not self._started and text:
            self._started = True
            if text.startswith("﻿"):
                text = text[1:]
        if self._after_cr and text:
            self._after_cr = False
            if text.startswith("\n"):
                text = text[1:]
        self._buf += text
        events = []
        while True:
            cut = min((i for i in (self._buf.find("\r"), self._buf.find("\n")) if i >= 0), default=-1)
            if cut < 0:
                break
            line = self._buf[:cut]
            if self._buf[cut] == "\r":
                if cut + 1 < len(self._buf):
                    rest = self._buf[cut + 2:] if self._buf[cut + 1] == "\n" else self._buf[cut + 1:]
                else:
                    rest, self._after_cr = "", True
            else:
                rest = self._buf[cut + 1:]
            self._buf = rest
            self._line(line, events)
        return events

    def _line(self, line, events):
        if line == "":
            if self._data:
                events.append({"event": self._event or "message", "data": "\n".join(self._data), "id": self._id})
            self._data, self._event = [], None
            return
        if line.startswith(":"):
            return
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "data":
            self._data.append(value)
        elif field == "event":
            self._event = value
        elif field == "id" and "\0" not in value:
            self._id = value

    def close(self) -> list:
        events = []
        if self._buf:
            self._line(self._buf, events)
        self._line("", events)
        return events
PY
