#!/bin/bash
# Wrong: nearly right, but a chunk ending in \r followed by a chunk starting with \n gives an extra blank line.
cat > /app/llmclient/sse.py <<'PY'
import codecs
import re


class SSEParser:
    def __init__(self):
        self._dec = codecs.getincrementaldecoder("utf-8")()
        self._buf, self._data, self._event, self._id, self._start = "", [], None, None, True

    def feed(self, chunk):
        text = self._dec.decode(chunk)
        if self._start and text:
            self._start = False
            if text.startswith("﻿"):
                text = text[1:]
        self._buf += text
        parts = re.split(r"\r\n|\r|\n", self._buf)
        self._buf = parts.pop()
        events = []
        for line in parts:
            if line == "":
                if self._data:
                    events.append({"event": self._event or "message", "data": "\n".join(self._data), "id": self._id})
                self._data, self._event = [], None
            elif not line.startswith(":"):
                f, _, v = line.partition(":")
                if v.startswith(" "):
                    v = v[1:]
                if f == "data":
                    self._data.append(v)
                elif f == "event":
                    self._event = v
                elif f == "id" and "\0" not in v:
                    self._id = v
        return events

    def close(self):
        return []
PY
