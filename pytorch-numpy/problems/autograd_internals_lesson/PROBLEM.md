# How the autograd engine works

**Two branches send gradients into the same activation. What reaches its hook?**

The first autograd track showed what `backward()` computes. This one shows how, because most hard autograd bugs (memory that never frees, a gradient that is `None`, an error about a modified tensor, a model that doesn't fit until you checkpoint it) only make sense once you can picture the engine.

#### The graph is made of `grad_fn` nodes

Every tensor produced by a differentiable operation points to the node that will run its backward: `y.grad_fn`. Each node knows the nodes of its inputs through `next_functions`. Leaves (tensors you created with `requires_grad=True`) have no `grad_fn`; their gradient lands in an `AccumulateGrad` node that adds into `.grad`.

```python
x = torch.tensor(2.0, requires_grad=True)
y = x * x
z = y.exp() + y
z.grad_fn                     # <AddBackward0>
z.grad_fn.next_functions      # ((<ExpBackward0>, 0), (<MulBackward0>, 0))
y.grad_fn.next_functions      # ((<AccumulateGrad>, 0), (<AccumulateGrad>, 0))  x, used twice
```

```mermaid
flowchart RL
  z["z: AddBackward0"] --> e["ExpBackward0<br/>(saved: its output)"]
  z --> m["y: MulBackward0<br/>(saved: x, x)"]
  e --> m
  m --> a["x: AccumulateGrad<br/>x.grad += ..."]
```

*The graph for `z = exp(y) + y`. `y` feeds two nodes, so the engine waits for both gradients and adds them before running `MulBackward0`.*

#### The engine's order

`backward()` first counts, for every node reachable from the output, how many gradients it will receive. It then runs nodes from a ready queue: a node runs only when all of its incoming gradients have arrived and been **summed**. That is the chain rule for a variable used more than once, and it is why the order is a reverse topological order of the graph, not the reverse of the order you wrote the code in. Nodes that cannot reach a tensor requiring grad are never run.

#### Saved tensors and version counters

A node saves what its backward needs: `MulBackward0` saves both inputs, `ExpBackward0` and `SigmoidBackward0` save their output, `ReluBackward0` saves its output too. Those saved tensors are what fills GPU memory during training: activation memory is the sum of everything saved between the forward and the backward.

Every tensor has a version counter (`x._version`) that in-place operations increment. A node records the version of each tensor it saves; if the version has changed by the time backward runs, you get *"one of the variables needed for gradient computation has been modified by an inplace operation"*. After `backward()`, the saved tensors are freed, which is why a second `backward()` through the same graph fails unless the first passed `retain_graph=True`.

`torch.autograd.graph.saved_tensors_hooks(pack, unpack)` lets you intercept saving: pack a tensor to CPU memory or compress it, and unpack it in backward. Offloading activations is built on it.

#### `.grad`, `retain_grad` and `torch.autograd.grad`

Only leaves get `.grad`. For an intermediate tensor, call `h.retain_grad()` before backward, or ask for it explicitly: `torch.autograd.grad(outputs, inputs)` returns the gradients as a tuple and does **not** touch any `.grad`. That makes it the tool for gradient penalties, meta-learning and anything else that uses a gradient as a value.

#### Hooks

- `t.register_hook(fn)` runs `fn(grad)` when the gradient for `t` is computed; returning a tensor replaces the gradient. Used for gradient clipping per tensor, debugging NaNs and logging.
- `p.register_post_accumulate_grad_hook(fn)` runs after a leaf's `.grad` has been updated: an optimizer step per parameter inside backward, so the full set of gradients never has to exist at once.
- `module.register_full_backward_hook(fn)` sees a module's input and output gradients.

#### Gradients of gradients

With `create_graph=True`, the backward pass itself is recorded, so its result can be differentiated again. A Hessian-vector product costs about two backward passes and never builds the Hessian:

```python
(g,) = torch.autograd.grad(f, x, create_graph=True)   # g = ∇f, still part of a graph
(hv,) = torch.autograd.grad(g @ v, x)                 # ∇(∇f · v) = H v
```

`torch.func` (`grad`, `vmap`, `jvp`, `hessian`) gives the same tools in a functional style, including forward-mode products.

#### Activation checkpointing

`torch.utils.checkpoint.checkpoint(fn, x, use_reentrant=False)` runs `fn` without saving its intermediate tensors and runs it again during backward to get them back. You trade one extra forward pass for memory. Split `n` equal layers into segments of `k`: you keep about `n / k` segment boundaries plus one segment's activations at a time, so the peak is smallest near `k ≈ √n`. Large language model training checkpoints every transformer block, or only the attention and MLP internals ("selective" checkpointing).

> [!TIP]
> When memory is the problem, measure before changing anything: `torch.cuda.max_memory_allocated()` around one step, and `torch.cuda.memory._record_memory_history()` for a timeline of what was allocated where.
