#### Approach

Two lines of arithmetic, with care for units: microseconds to seconds, and a ceiling at the end (a fraction of a
server is a whole server). The small epsilon keeps an exact fit from rounding up.

#### Reading the result

The answer is proportional to every input, so the levers are visible: fewer candidates per request (a better
retriever, a light ranker in front), cheaper scoring per candidate (distillation, quantisation, caching user-side
computation once per request instead of per candidate), and a higher safe utilisation (better load balancing). In the
interview, compute the fleet, then say which lever you would pull and what it costs in quality.

#### With a GPU ranker

Batch all candidates of a request (or several requests) into one forward pass; the unit becomes requests per second
per GPU at a latency target, measured by benchmark, and the fleet is `peak_qps / per_gpu_qps / utilisation`.
