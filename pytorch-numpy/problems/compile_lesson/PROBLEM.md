# torch.compile from the inside

`model = torch.compile(model)` is one line, and it usually makes training and inference faster. When it doesn't, or when the first step takes four minutes, or when the speed-up disappears after a change to the data, the reasons are always the same handful, and they follow from how the compiler is built.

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

Shapes get special treatment. The first trace specializes on exact sizes. When a later call differs in some dimension, Dynamo recompiles with that dimension marked **dynamic** (a symbolic size), so one graph then serves all values of it ("automatic dynamic shapes"). `dynamic=True` asks for symbolic sizes from the start; `torch._dynamo.mark_dynamic(x, 0)` marks one dimension.

After a fixed number of recompiles of the same function (`torch._dynamo.config.recompile_limit`, 8 by default; called `cache_size_limit` in older releases), Dynamo gives up on it and runs it eagerly from then on, with a warning in the log. A model that is fast for the first few batches and then exactly as slow as eager has usually hit this limit.

#### Graph breaks

When Dynamo meets something it cannot record, it ends the graph, runs that bytecode in plain Python, and starts a new graph afterwards: a **graph break**. Common causes:

- A Python branch on a tensor's **value**: `if loss > 0:`, `if x.sum() == 0:`.
- Reading a value to the host: `.item()`, `.tolist()`, `.numpy()` (unless scalar capture is turned on).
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
