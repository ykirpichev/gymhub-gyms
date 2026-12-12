# torch.compile from the inside

**A deployment hits its compile limit. Can it still serve a familiar shape from cache?**

A slow first batch can reflect tracing and code generation. Repeated slow batches may signal a guard failure. Follow one call through the pipeline, then look for the evidence that distinguishes these cases.

#### The pipeline

```mermaid
flowchart LR
  py["Python function<br/>(bytecode)"] --> dy["TorchDynamo<br/>FX graph + guards"]
  dy --> aot["AOTAutograd<br/>forward and backward graphs"]
  aot --> ind["TorchInductor<br/>fusion, scheduling"]
  ind --> k["Triton kernels (GPU)<br/>C++ / OpenMP (CPU)"]
  dy -. "graph break" .-> eager["run that part in eager Python"]
```

*Dynamo turns the Python into graphs; AOTAutograd derives the backward graph ahead of time; Inductor generates fused kernels. Anything Dynamo cannot put in a graph runs as ordinary Python between graphs.*

1. **TorchDynamo** hooks into CPython's frame evaluation. When a compiled function is called, it reads the function's bytecode and *symbolically runs* it, recording every tensor operation into an **FX graph**. Python-level logic (loops over a fixed list, `if self.training`, attribute lookups) is executed at trace time and disappears from the graph.
2. **AOTAutograd** traces the forward graph through autograd to get the backward graph too, and decomposes operations into a smaller set of primitive ATen ops. That is how the compiler can fuse across the backward pass.
3. **TorchInductor** groups the primitive ops: chains of elementwise operations are **fused** into one kernel, reductions take elementwise prologues and epilogues, and matmuls go to cuBLAS or to generated Triton templates. On a GPU it writes Triton code; on a CPU, C++ with OpenMP.

#### Guards and recompiles

The graph is only valid for inputs like the ones it was traced with. Dynamo attaches **guards** to it: checks on each tensor's dtype, device, rank, sizes and `requires_grad`, and on the Python values the trace depended on (a global flag, an integer argument, `self.training`). Every call checks the guards of the cached graphs; if none pass, Dynamo traces again: a **recompile**.

With automatic dynamic shapes, the compiler can first specialize on exact sizes and later generalize dimensions it sees change. `dynamic=True` requests symbolic sizes from the start. Some operations still impose size constraints.

A per-function limit bounds how many graph variants Dynamo caches. Under ordinary partial-graph compilation, a new unmatched input can fall back to eager execution once the cache is full. Earlier variants can still serve matching calls. Inspect `TORCH_LOGS="recompiles"` to see which guards failed.

#### Graph breaks

When Dynamo meets something it cannot record, it ends the graph, runs that bytecode in plain Python, and starts a new graph afterwards: a **graph break**. Common causes:

- A Python branch on a tensor's **value**: `if loss > 0:`, `if x.sum() == 0:`.
- Extracting a scalar with `.item()` when scalar capture is disabled. Even when extraction is captured, a Python branch on the value can still split the graph.
- Calls into code Dynamo cannot see into: C extensions that are not registered as PyTorch custom ops, some third-party libraries.

Each break costs a round trip through Python and splits the graph, so fusion stops at the break. A few breaks are fine; one inside a transformer block, repeated 48 times, is not. `torch.compile(fn, fullgraph=True)` turns any break into an error, which is the quickest way to find them.

#### Modes

- Default: a balance of compile time and speed.
- `mode="reduce-overhead"`: also captures **CUDA graphs**, replaying a whole step's kernel launches with one call. It helps when the GPU is waiting on Python and kernel launches (small batches, inference, decoding), and needs static memory addresses, so it copies inputs into fixed buffers.
- `mode="max-autotune"`: benchmarks many kernel configurations, including Triton matmul templates, and keeps the fastest. Slower to compile.

#### Finding out what happened

- `TORCH_LOGS="graph_breaks,recompiles" python train.py` prints each break and each recompile with the reason (for a recompile, the guard that failed, such as a size mismatch at some index).
- `torch._dynamo.explain(fn)(*args)` returns the number of graphs, the breaks and their reasons.
- `TORCH_LOGS="output_code"` prints the generated kernels.
- Benchmark only after warm-up: the first call (and the first call of every new shape) includes compilation, which can take minutes on a large model. The compiled kernels are cached on disk for later runs.

> [!TIP]
> When a compiled model is slow, look in this order: recompiles (did it fall back to eager?), graph breaks (how many graphs?), then the kernels themselves.
