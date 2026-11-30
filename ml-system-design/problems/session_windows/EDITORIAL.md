#### Approach

Session windows are defined per key by the data itself, so the natural implementation groups by user, sorts, and
splits wherever the gap is exceeded. `O(n log n)` for the sorts.

#### In a stream

A session can only be closed once the watermark passes `last event + gap`; until then a new event may extend it, and a
late event may even **merge** two sessions. Stream processors implement session windows as mergeable windows for that
reason. For features, the open session matters most: "items viewed in this session" is a strong signal for the next
recommendation, and it lives in a low-latency store keyed by session id.
