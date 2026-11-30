# Sessions from a click stream

Write `solve(events, gap)`.

- `events`: a list of `[user, time]` in any order (string user, integer time).
- A user's events, sorted by time, belong to the same session while each one is **at most** `gap` after the previous;
  a larger difference starts a new session.

Return a list of `[user, n_sessions, longest]` sorted by user, where `longest` is the largest `last − first` time of
any of the user's sessions (0 for a session of one event).

```
solve([["u", 0], ["u", 5], ["u", 40], ["v", 3], ["u", 47]], 10) -> [["u", 2, 7], ["v", 1, 0]]
```

#### Follow-ups

- In a stream, when can a session be emitted as final?
- Which ranking features would you compute per session?
