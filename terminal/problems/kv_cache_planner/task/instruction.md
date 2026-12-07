# Fix the KV-cache capacity planner

Before a launch, the serving team sizes GPU fleets with the planner in `/app`:

```
cd /app && python3 -m planner models/gqa-8b.json --gpu-gib 80 --context 8192
```

Its answers are off: it says the grouped-query-attention model fits about as many sequences as the
dense one, and the fleet it sized last quarter ran out of KV-cache blocks under load. The rules
everyone agreed on are in `/app/CAPACITY.md`.

Fix `planner/capacity.py` so that `max_concurrent_sequences` follows `CAPACITY.md` exactly. Keep the
function's name and signature (and the `python3 -m planner` command working). Hidden tests call it
with many model configs, GPU sizes, context lengths and dtypes.
