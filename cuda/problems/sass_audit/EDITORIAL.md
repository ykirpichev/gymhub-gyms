#### Idea
Split off the mnemonic, look it up, count. Matching must be exact: `LDGX` is not `LDG`.

#### How to read the result
- `local` in a hot loop: spills (or a local array indexed at run time). Fewer live values, a larger register budget,
  or smaller unrolling.
- `double` in a float kernel: an unsuffixed literal or a `double` math function.
- `barrier` inside the innermost loop: restructure so that warps synchronize once per tile, not once per element.
- No `tensor` in a kernel meant to use Tensor Cores: the library fell back to a scalar path (wrong data type or
  alignment).
- Two `global` loads where the source has one: the compiler could not prove that a store did not alias; add
  `__restrict__`.

#### Pitfalls
- Real SASS varies between architectures and toolkit versions. Treat a table like this one as a first filter and look
  up anything unfamiliar.
