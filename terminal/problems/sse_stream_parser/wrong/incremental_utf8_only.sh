#!/bin/bash
# Wrong: fixes UTF-8 and partial lines, but treats a split \r\n as two line endings and strips all spaces.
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
            text = text.lstrip("﻿")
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
                v = v.lstrip(" ")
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
