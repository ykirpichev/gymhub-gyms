# Event-time windows with a watermark

Write `solve(events, size, lateness)` for a stream processor that counts events per key in **tumbling windows** of
event time.

- `events`: in **arrival** order, a list of `[event_time, key]` (integer time, string key).
- Window of time `t`: it starts at `(t // size) * size` and ends `size` later.
- The **watermark** starts below every time. Process the events one by one:
  1. If the event's window end is **at or below** the current watermark, the window has closed: the event is dropped.
  2. Otherwise it is counted in `(key, window_start)`.
  3. Then the watermark becomes `max(watermark, event_time − lateness)`.

Return `[counts, dropped]`: `counts` a list of `[key, window_start, count]` sorted by key then window start, and
`dropped` the number of dropped events.

```
events = [[1, "a"], [12, "a"], [3, "a"], [25, "b"], [8, "a"], [22, "a"]]
solve(events, 10, 5) -> [[["a", 0, 2], ["a", 10, 1], ["a", 20, 1], ["b", 20, 1]], 1]
```

After `[12, "a"]` the watermark is 7, so `[3, "a"]` still counts (its window ends at 10). After `[25, "b"]` the
watermark is 20, so windows `[0, 10)` and `[10, 20)` are closed and `[8, "a"]` is dropped.

#### What interviewers look for

- Windows on event time, not arrival time.
- A clear statement of what happens to late data and why some must be dropped or corrected later.
- The trade-off of allowed lateness: completeness against latency and memory.

#### Follow-ups

- Instead of dropping, how would you correct a closed window's count in the online store?
- How would you compute "clicks in the last 30 minutes, updated every minute" cheaply?
