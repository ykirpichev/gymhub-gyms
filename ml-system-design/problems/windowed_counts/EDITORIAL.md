#### Approach

Keep the watermark as a single number and the counts in a dictionary. The order of the three steps matters: an event
is judged against the watermark **before** it advances it, so an event can never close its own window.

#### Choosing the lateness

Lateness is the knob between correctness and freshness. With `lateness = 0`, any out-of-order event whose window is
already behind the newest event is lost (the fourth test). With large lateness, every window stays open long, so
results are final later and the processor holds more state. Real systems often emit **early** results for open
windows (so the feature is fresh) and **late** updates (so it ends correct), and keep a nightly batch job as the
source of truth for training.

#### Pitfalls

- Windowing by arrival time: a backlog of two hours of events arriving at once looks like a burst of clicks.
- A watermark driven by one slow partition: production watermarks take the minimum over partitions, so one stuck
  partition stalls every window. Idle-partition detection exists for that.
