# Stream text with stop strings

A server streams a model's reply token by token. Two things go wrong in a simple version: an emoji split over two tokens shows up as `��`, and half of a stop string such as `</tool>` is already on the user's screen when the rest arrives.

Write `StreamingDetokenizer(vocab, stop)`.

- `vocab`: a list of `bytes`, one per token id. A token may hold any bytes, including part of a character.
- `stop`: a list of non-empty strings, possibly empty.

| Member | Behavior |
|---|---|
| `push(token_id) -> str` | feed one token, return the new text that is safe to show |
| `finish() -> str` | the model ended: return whatever is still held back |
| `stopped` | `True` once a stop string has been found |

**Decoding.** Bytes are UTF-8. An incomplete character at the end is held until its remaining bytes arrive. Invalid bytes become `U+FFFD`, exactly as `bytes.decode("utf-8", errors="replace")` would decode the whole byte stream. At `finish()`, an incomplete character becomes `U+FFFD` too.

**Stopping.** Look at the decoded text one character at a time. At the first character that completes any stop string, the reply ends just before that stop string. If that character completes several, the longest one is removed. Text after it is dropped, and every later `push` or `finish` returns `""`.

**Holding back.** A `push` must return every character that is already certain to be shown. Hold back only the longest end of the text that could still grow into a stop string.

```
vocab = [b"Hi ", b"\xf0\x9f", b"\x99\x82", b"<", b"b>", b"/s>", b"!"]
d = StreamingDetokenizer(vocab, ["</s>"])
[d.push(t) for t in [0, 1, 2, 3, 4, 3, 5, 6]]
-> ["Hi ", "", "🙂", "", "<b>", "", "", ""]
d.stopped -> True
```

The first `<` is held until `b>` shows that it was not a stop string. One test streams 200,000 tokens and must finish in 10 seconds.

**Follow-ups** (answered in the worked solution)

- Why check stop strings on text and not on token ids?
- The API reports token log probabilities. What do you report for tokens removed by a stop string?
