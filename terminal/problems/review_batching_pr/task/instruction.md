# Review the batching PR

A teammate's PR to the model server's request batcher has just landed on your branch in `/app`
(`batcher/batching.py`). It sorts requests by length so batches carry less padding. Its description
says "tests pass", and they do: `python3 -m unittest -q` in `/app`.

Before it ships, review it against the contract in `/app/README.md` and fix every way the code breaks
that contract. Keep the PR's idea (length-sorted, greedily packed batches) and the public function
`batcher.run_batched` with its signature.

Hidden tests call `run_batched` with many request mixes and a model that checks every batch it gets.
They check the results, that every batch respects both limits, and that you make no more model calls
than the greedy packing in the README.
