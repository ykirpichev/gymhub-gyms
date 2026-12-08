#!/bin/bash
# Part "stream": incremental UTF-8 decoder, stop strings across tokens, hold back a possible stop prefix.
set -e
cat > /app/serve/stream.py <<'PY'
"""Streaming detokenizer (part: stream): turn token bytes into text as they arrive, and stop at a stop
string, without ever taking back text already sent.

Decoder(stops)
    stops: list of non-empty strings.

push(data: bytes) -> str
    Add one token's bytes and return the text that is now certain, which is:
      1. Decode incrementally as UTF-8 with errors="replace": a character whose bytes have not all arrived
         yet is held back; bytes that can never form a valid character become U+FFFD exactly as
         bytes.decode("utf-8", "replace") would.
      2. Of the decoded text not sent yet, if a stop string occurs in it, send the text before the earliest
         occurrence, mark the decoder stopped, and drop the rest.
      3. Otherwise hold back the longest end of it that is the start of some stop string (shorter than that
         stop string), and send the rest.
    After the decoder has stopped, push returns "" and changes nothing.
flush() -> str
    The end of the stream: decode whatever bytes are held as final (U+FFFD for an incomplete character, as
    bytes.decode would) and return all text not sent yet, cut at a stop string if one occurs (then the
    decoder is stopped). After a stop, "".
stopped -> bool
    Whether a stop string has been seen.

So the concatenation of everything sent equals the whole byte stream decoded with errors="replace",
cut before the earliest stop string.
"""
import codecs


class Decoder:
    def __init__(self, stops):
        self.stops = [s for s in stops if s]
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.pending = ""
        self.stopped = False

    def _emit(self, final):
        text = self.pending
        hits = [i for i in (text.find(s) for s in self.stops) if i >= 0]
        if hits:
            self.stopped = True
            self.pending = ""
            return text[:min(hits)]
        hold = 0 if final else max([k for s in self.stops for k in range(1, len(s)) if text.endswith(s[:k])], default=0)
        self.pending = text[len(text) - hold:] if hold else ""
        return text[:len(text) - hold]

    def push(self, data):
        if self.stopped:
            return ""
        self.pending += self.decoder.decode(bytes(data))
        return self._emit(final=False)

    def flush(self):
        if self.stopped:
            return ""
        self.pending += self.decoder.decode(b"", final=True)
        return self._emit(final=True)
PY
