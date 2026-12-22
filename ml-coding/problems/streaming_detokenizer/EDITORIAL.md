#### Approach

Two buffers sit between the tokens and the screen. The incremental decoder holds incomplete characters. `held` holds text that might be the start of a stop string.

After each character, check for a complete stop string first. Otherwise show everything except the longest end of `held` that is a prefix of a stop string. That end is all that a later character can turn into a match, so nothing certain is delayed.

Working character by character makes the output independent of how the text was cut into tokens.

#### A solution

```python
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
```

#### What it costs

`held` never reaches the length `S` of the longest stop string, so a character costs `O(k · S²)` for `k` stop strings in the worst case and close to nothing for ordinary text. Rescanning the whole reply at every token is quadratic in its length. With many stop strings, an Aho–Corasick automaton replaces both checks.

#### Pitfalls

- Decoding each token on its own with `errors="replace"`: every split character becomes several `U+FFFD`.
- Holding back a fixed `S - 1` characters. The text then always lags, even with no stop string in sight.
- Releasing all of `held` when a partial match fails. After `<<`, the second `<` can still start `</s>`.
- Forgetting the held text in `finish()`. A reply that ends in `<` loses its last character.

#### Follow-up answers

- **Text, not ids.** The same string can be cut into tokens in many ways, and a stop string can begin in the middle of a token. Ids are right for special tokens such as end-of-turn, which are a single id.
- **Log probabilities.** Report the tokens whose text was shown at least in part, and say in the API reference that a token cut by a stop string is included or excluded. Usage billing normally counts every token generated.
