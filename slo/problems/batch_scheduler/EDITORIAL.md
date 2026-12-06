#### What the starter does
It prefills every admitted prompt in one step. Each document request makes one step of 110 to 290 ms, and every
request that is decoding at that moment gets a gap that long between two of its tokens. With a document request every
half second or so, most chat replies see at least one such stall: goodput collapses even though the first tokens
arrive quickly. It also admits whatever fits right now, so as replies grow, the cache overflows and requests are
preempted and recomputed.

#### The fix
- **Chunked prefill with a token budget.** At most 1,024 prompt tokens per step bounds each step at about
  `6 + 36 + 0.06 × decoders` ms, far under the 150 ms gap target. Running requests that are part-way through their
  prompt get the budget first, so a started prompt finishes before new ones begin, which keeps TTFT in order.
- **Admission with headroom.** Count the cache already used, the prompt tokens that partly prefilled requests will still
  need, and keep 15% free for the tokens running requests will generate. Admit in arrival order while a request's whole
  prompt fits in what is left. No preemptions happen.

#### Choosing the budget
Every step pays a fixed 6 ms, so a small budget spends a larger share of time on overhead and lowers throughput, and at
9 to 10 requests per second the queue then grows and TTFT suffers. A large budget makes long steps and large gaps. 1,024
to 2,048 tokens meets both targets here; real servers tune the same knob against their own step-cost curve.

#### Pitfalls
- Spending the budget on new arrivals while older prompts sit half-prefilled: everyone's first token comes later.
- Treating `kv_used` as all that is needed: partly prefilled prompts still need their remaining tokens.
- Forgetting that `waiting` can hold preempted requests, whose `to_prefill` includes their generated tokens.
