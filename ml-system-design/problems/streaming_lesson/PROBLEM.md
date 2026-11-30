# Lesson: features that are fresh and correct

"How many times was this item clicked in the last 30 minutes?" is one of the strongest ranking features there is,
and one of the easiest to get wrong. Senior rounds probe exactly this: how the number is computed, how fresh it is,
whether training saw the same number serving did, and what happens when events arrive late.

##### Two pipelines, one definition

```mermaid
flowchart LR
  E["event stream (Kafka, Pub/Sub)"] --> S["stream processor: windows, aggregates"]
  S --> O["online store (key-value, ms reads)"]
  E --> L["data lake (raw events)"]
  L --> B["batch jobs: same definitions, backfills"]
  B --> F["offline store (point-in-time snapshots)"]
  S --> F
  O --> R["ranker at serving"]
  F --> T["training sets"]
```

The **lambda** architecture computes features twice, in a stream for freshness and in batch for correctness, and is a
classic source of training/serving skew when the two implementations disagree. The **kappa** style computes once in
the stream and replays the log for backfills. Feature platforms (Feast, Tecton, in-house stores like Michelangelo's)
exist mainly to make one definition produce both the online value and the point-in-time-correct offline value.

##### Event time, processing time and watermarks

A click happens at **event time** and reaches the processor at **processing time**, seconds or hours later (phones go
offline, queues back up). Windows must be defined on event time, or a backlog will look like a traffic spike. The
processor cannot wait forever for stragglers, so it tracks a **watermark**: a guess that "no more events older than
`W` will arrive". A common heuristic is `W = max event time seen − allowed lateness`. When the watermark passes the end
of a window, the window is final; later events for it are dropped, or sent to a side output and corrected in batch.

<figure class="diagram"><svg viewBox="0 0 640 170" width="640" role="img" aria-label="Events, windows and the watermark">
<line x1="20" y1="120" x2="620" y2="120" class="d-line" marker-end="url(#d-arrow)"/>
<text x="600" y="145" class="d-muted" text-anchor="end">event time</text>
<rect x="40" y="40" width="180" height="70" class="d-fill"/>
<rect x="220" y="40" width="180" height="70" class="d-a"/>
<rect x="400" y="40" width="180" height="70" class="d-box"/>
<text x="130" y="30" class="d-text" text-anchor="middle">window [0, 10): closed</text>
<text x="310" y="30" class="d-text" text-anchor="middle">window [10, 20): open</text>
<text x="490" y="30" class="d-text" text-anchor="middle">window [20, 30)</text>
<line x1="250" y1="35" x2="250" y2="125" class="d-line"/>
<text x="254" y="140" class="d-text">watermark = 12</text>
<circle cx="100" cy="80" r="6" class="d-c"/>
<text x="112" y="84" class="d-muted">late event: dropped</text>
<circle cx="330" cy="80" r="6" class="d-c"/>
<text x="342" y="84" class="d-muted">counted</text>
</svg>
<figcaption>Once the watermark passes 10, the window [0, 10) is final. A late event with event time 6 arriving now is dropped (or corrected later in batch); an event at 16 still lands in its open window.</figcaption></figure>

Allowed lateness is a trade-off: larger means more complete counts but later results and more state held in memory.

##### Windows

| window | what it is | typical feature |
|---|---|---|
| tumbling | fixed, non-overlapping intervals | clicks per item per hour |
| sliding (hopping) | fixed length, starting every `s` | clicks in the last 30 minutes, updated every minute |
| session | events separated by gaps shorter than `g` | items viewed in the current session |
| cumulative | everything since a start point | lifetime purchases of a user |

##### Exactly once, or at least idempotent

Stream processors checkpoint their state and replay from the log after a failure. Without care, a replay counts the
same click twice. **Exactly-once** processing (transactional sinks, or idempotent writes keyed by event id) matters for
counts and money; for a "clicks in 30 minutes" feature, at-least-once with deduplication on event id is usually enough.

##### Counting at scale with sketches

Exact distinct counts and per-key counts over billions of keys do not fit in memory. Sketches trade exactness for
fixed memory:

- **Count-min sketch**: `d` rows of `w` counters with independent hashes; add increments one counter per row; the
  estimate is the minimum over rows. It never under-counts, and with $w = \lceil e/\varepsilon \rceil$ the over-count
  is at most $\varepsilon N$ with probability ${1 - e^{-d}}$.
- **HyperLogLog**: distinct counts (unique users per item) in a few kilobytes with about 1% error, mergeable across
  shards and time windows.

##### Feature hashing

High-cardinality categorical features (query terms, user × item crosses) can be hashed into `m` buckets instead of
keeping a vocabulary. New values need no retraining of the vocabulary, memory is fixed, and the cost is collisions. If
`n` distinct values go into `m` buckets, about $m e^{-n/m}$ buckets stay empty; at `n = m`, 37% of buckets are empty,
so a lot of values share.

##### Backfills

A new feature has no history, but the model needs months of training data with it. A **backfill** recomputes it for
the past from raw logs using the same definition, as of each training example's timestamp, validates it against the
live stream for the days where both exist, and only then is used for training. Skipping the comparison is how a
feature ends up meaning one thing in training and another in serving.

##### Where to go next
- Akidau et al., *The Dataflow Model* (VLDB 2015), and Akidau, Chernyak, Lax, *Streaming Systems* (O'Reilly).
- Cormode and Muthukrishnan, *An Improved Data Stream Summary: The Count-Min Sketch and its Applications* (2005).
- Weinberger et al., *Feature Hashing for Large Scale Multitask Learning* (ICML 2009).
