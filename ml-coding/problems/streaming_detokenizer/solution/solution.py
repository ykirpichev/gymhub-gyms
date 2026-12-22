import codecs


class StreamingDetokenizer:
    stopped: bool

    def __init__(self, vocab: list[bytes], stop: list[str]) -> None:
        self.vocab = vocab
        self.stop = sorted(stop, key=len, reverse=True)
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.held = ""
        self.stopped = False

    def push(self, token_id: int) -> str:
        return self._feed(self.vocab[token_id], final=False)

    def finish(self) -> str:
        shown = self._feed(b"", final=True)
        if not self.stopped:
            shown, self.held = shown + self.held, ""
        return shown

    def _feed(self, data: bytes, final: bool) -> str:
        if self.stopped:
            return ""
        shown = []
        for char in self.decoder.decode(data, final):
            self.held += char
            for stop in self.stop:  # longest first
                if self.held.endswith(stop):
                    self.stopped = True
                    shown.append(self.held[: -len(stop)])
                    self.held = ""
                    return "".join(shown)
            keep = self._could_grow()
            cut = len(self.held) - keep
            shown.append(self.held[:cut])
            self.held = self.held[cut:]
        return "".join(shown)

    def _could_grow(self) -> int:
        """Length of the longest end of `held` that starts some stop string."""
        for size in range(len(self.held), 0, -1):
            if any(stop.startswith(self.held[-size:]) for stop in self.stop):
                return size
        return 0
