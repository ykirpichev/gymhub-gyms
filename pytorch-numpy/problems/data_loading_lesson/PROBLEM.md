# The input pipeline

**Padding eats up your token budget. Which sequences should share a batch?**

If a GPU goes idle between steps, time the next batch separately from the model. Long waits can come from disk access, decoding, padding, or a slow transfer to the device.

#### The pieces

```mermaid
flowchart LR
  s["Sampler<br/>(index order)"] --> bs["Batch sampler<br/>(groups indices)"]
  bs --> w["Worker processes<br/>dataset[i] for each index"]
  w --> c["collate_fn<br/>list of samples to a batch"]
  c --> p["pin_memory thread"]
  p --> m["Main process<br/>x.to('cuda', non_blocking=True)"]
```

*Who does what in a DataLoader. With multiple workers the main process dispatches indices while workers load and collate future batches. With zero workers the main process does this work itself.*

- A **map-style `Dataset`** has `__len__` and `__getitem__(i)`. An **`IterableDataset`** has `__iter__` and yields samples, for streams and sharded files where random access is expensive.
- The **sampler** decides the order of indices: `SequentialSampler`, `RandomSampler` (what `shuffle=True` uses), `DistributedSampler`, or your own. The **batch sampler** groups them, normally into fixed-size batches, but it can also build batches of different sizes, as the bucketing exercise below does.
- **`collate_fn`** turns a list of samples into one batch. The default stacks tensors, which fails for sequences of different lengths: that is where padding goes.
- **`num_workers`** worker processes each hold a copy of the dataset and build whole batches; each keeps `prefetch_factor` batches (2 by default) ready. `persistent_workers=True` keeps them alive between epochs instead of starting new processes each time.
- **`pin_memory=True`** puts batches in page-locked host memory, which the GPU can copy from directly and asynchronously; then `x.to("cuda", non_blocking=True)` can return control to Python while the transfer is pending.

#### Does the transfer overlap?

Read each line from left to right. A single stream executes in order. A separate copy stream can transfer the next batch while the current batch computes, provided the device supports concurrent copy and compute.

```text
One stream    [compute A][copy B   ][compute B]
Two streams
  compute     [compute A][compute B]
  transfer    [copy B   ]
```

In the two-stream case, compute B can start as soon as both compute A and copy B finish. Record an event after the copy and make the compute stream wait for it before reading B. Keep the pinned source alive and unchanged until the transfer completes. A profiler timeline can confirm whether the operations actually overlap.

#### Workers and random numbers

Each worker is a separate process. PyTorch seeds each worker's `torch` and Python `random` generators (and NumPy's global generator) with a different seed derived from a base seed and the worker id. But any random **object** the dataset created in `__init__`, like `self.rng = np.random.default_rng(0)`, is copied into every worker in the same state, so all workers draw the same numbers. Create such generators inside the worker: lazily on first use, or in a `worker_init_fn` that reads `torch.utils.data.get_worker_info().seed`.

#### Iterable datasets and sharding

With an `IterableDataset`, every worker runs the same `__iter__` over the same data, so with 4 workers each sample arrives 4 times. Each worker must take its own share, using `get_worker_info()` (`id`, `num_workers`), and with several GPUs, its rank's share too. In distributed training every rank must also produce the **same number of batches**: a rank that runs out early stops calling all-reduce, and the others wait for it forever.

#### Distributed sampling

`DistributedSampler(dataset, num_replicas, rank)` assigns different **positions** to each rank. It pads the index list by repeating its beginning until the length divides evenly (or drops the tail with `drop_last=True`), then rank `r` takes every `num_replicas`-th index starting at `r`. For five items, two ranks and no shuffling, the ranks see `[0, 2, 4]` and `[1, 3, 0]`. Which sample counts twice in a validation metric? Sample 0 appears in two positions. For exact evaluation, exclude duplicated padding from both the metric sum and its count. Dropping the tail would omit a real sample.

With shuffling, the permutation is seeded with `seed + epoch`, so **you must call `sampler.set_epoch(epoch)`** at the start of each epoch, or every epoch sees the same order.

#### Variable-length data

Sequences of different lengths are padded to the longest in their batch, and a mask tells the model which positions are real. Padding is wasted compute: a batch with one 512-token sequence and thirty-one 40-token ones is mostly padding. Two fixes:

- **Bucketing**: sort (or roughly group) by length so each batch holds similar lengths.
- **Token budgets**: instead of a fixed number of sequences, fill each batch up to a fixed number of tokens, `batch_size × max_len ≤ budget`, so short sequences make big batches and long ones small batches. Memory use per step stays roughly constant.

LLM pretraining avoids padding entirely by **packing** documents end to end into fixed-length rows, with an attention mask (or position resets) at document boundaries.

> [!TIP]
> To find out whether you are input-bound, time the loader alone (`for batch in loader: pass`) and compare with the step time. If the loader is slower, add workers, move decoding or augmentation to the GPU, or store data in a format that is cheaper to read.
