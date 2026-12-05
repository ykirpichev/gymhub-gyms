# Lesson: from C++ to SASS and back

So far the compiler has been a black box that turns kernels into something fast. The people who write the fastest
kernels open that box daily: they read what the compiler produced, hand it the one instruction it would not pick, and
use the sanitizer and the debugger instead of `printf`. None of this is hard, and all of it is installed with the CUDA
toolkit.

### The pipeline

`nvcc` is a driver, not a compiler. It splits the file and sends each half down its own path:

```mermaid
flowchart TB
    src[kernel.cu] --> split{nvcc}
    split -->|host code| host[gcc, clang or MSVC]
    split -->|device code| nvvm[NVVM IR, an LLVM dialect]
    nvvm --> ptx[PTX, a virtual assembly]
    ptx --> ptxas[ptxas]
    ptxas --> sass[SASS in a cubin, per architecture]
    sass --> fat[fat binary]
    ptx -.->|kept for JIT| fat
    host --> obj[object file]
    fat --> obj
```

- **NVVM IR** is LLVM IR with GPU conventions. The usual LLVM optimizations run here.
- **PTX** (Parallel Thread eXecution) is a text assembly for a *virtual* machine: unlimited typed registers, one
  thread's view of the program, and instructions that exist on every GPU or are marked with the architecture they
  need. PTX is the stable, documented interface: Triton, Numba and every other GPU compiler emit PTX and stop there.
- **`ptxas`** is the real back end. It allocates registers, schedules instructions and emits **SASS**, the machine
  code of one architecture (`sm_80` for Ampere, `sm_90` for Hopper, `sm_100` for data-center Blackwell). SASS is not
  documented as a language, but it is readable, and it is what the profiler shows you.
- The **fat binary** embedded in your object file holds one SASS image per requested architecture and, optionally, the
  PTX. At load time the driver picks the image that matches the GPU. If none matches and PTX is present, the driver
  compiles the PTX on the spot (JIT) and caches the result on disk, which is why the first run on a new GPU can be slow.

The flags that control this:

| Flag | Effect |
|---|---|
| `-arch=sm_90` | generate PTX and SASS for one architecture |
| `-gencode arch=compute_80,code=sm_80` | one explicit pair; repeat the flag to target several GPUs |
| `-gencode arch=compute_80,code=compute_80` | embed PTX only: JIT on whatever GPU runs it |
| `-ptx` | stop after PTX and write `kernel.ptx` |
| `--keep` | keep every intermediate file |
| `-Xptxas -v` | print registers, stack and shared memory used by each kernel |
| `-lineinfo` | source line table for profilers and the sanitizer; does not change the code |
| `-g -G` | host and device debug information; `-G` **turns device optimizations off** |

Code generated for an older architecture runs on a newer one, without the newer one's instructions. A kernel that uses
`wgmma` only exists in the `sm_90` image.

### Looking at the result

```
nvcc -arch=sm_90 -ptx kernel.cu                 # kernel.ptx
cuobjdump -ptx -sass kernel.o                   # PTX and SASS of every kernel in an object or executable
cuobjdump -xelf all kernel.o                    # extract the cubins, then:
nvdisasm -g kernel.sm_90.cubin                  # SASS with source lines (also: -cfg, a control-flow graph)
```

In Triton the compiled kernel keeps the same stages (its own IR, LLVM IR, PTX), and in Nsight Compute the *Source*
page shows SASS next to your lines when the code was built with `-lineinfo`.

### Reading PTX

This is SAXPY (`y[i] = a * x[i] + y[i]` for `i < n`), lightly simplified:

```
.visible .entry saxpy(.param .u64 x, .param .u64 y, .param .f32 a, .param .u32 n)
{
    .reg .pred %p<2>;  .reg .f32 %f<5>;  .reg .b32 %r<6>;  .reg .b64 %rd<8>;

    ld.param.u64    %rd1, [x];
    ld.param.u64    %rd2, [y];
    ld.param.f32    %f1, [a];
    ld.param.u32    %r1, [n];
    mov.u32         %r2, %ctaid.x;            // blockIdx.x
    mov.u32         %r3, %ntid.x;             // blockDim.x
    mov.u32         %r4, %tid.x;              // threadIdx.x
    mad.lo.s32      %r5, %r2, %r3, %r4;       // i = blockIdx.x * blockDim.x + threadIdx.x
    setp.ge.s32     %p1, %r5, %r1;            // p1 = (i >= n)
    @%p1 bra        $L_end;                   // predicated branch
    mul.wide.s32    %rd3, %r5, 4;             // 64-bit byte offset
    add.s64         %rd4, %rd1, %rd3;
    add.s64         %rd5, %rd2, %rd3;
    ld.global.f32   %f2, [%rd4];              // x[i]
    ld.global.f32   %f3, [%rd5];              // y[i]
    fma.rn.f32      %f4, %f1, %f2, %f3;       // a * x[i] + y[i], round to nearest
    st.global.f32   [%rd5], %f4;
$L_end:
    ret;
}
```

Everything you need to read PTX is here:

- An instruction is `opcode.modifiers.type destination, sources`. The type suffix is the truth about precision: an
  `.f64` in a float kernel is a double literal you did not mean.
- `ld` and `st` name the **state space**: `.global`, `.shared`, `.local` (the thread's stack: spills and local
  arrays), `.param`, `.const`.
- The built-in variables are special registers: `%tid`, `%ntid`, `%ctaid`, `%nctaid`.
- `@%p` in front of an instruction makes it conditional on a predicate register. Short `if`s become predicated
  instructions rather than branches.
- The multiply and the add became one `fma`: contraction is on by default. `-fmad=false` turns it off when you need
  bit-for-bit agreement with a CPU that did not contract.

PTX has no register limit and no schedule, so it cannot tell you about spills or stalls. For those, read SASS (the
profiling deep dive lists the mnemonics).

### Inline PTX: the instruction the compiler would not pick

Some instructions have no C++ spelling, or the intrinsic hides a choice you want to make. CUDA accepts PTX inline, in
the syntax of GCC's `asm`:

```cuda
__device__ unsigned add_with_carry_out(unsigned a, unsigned b, unsigned& carry) {
    unsigned lo;
    asm volatile("add.cc.u32 %0, %2, %3; addc.u32 %1, 0, 0;"
                 : "=r"(lo), "=r"(carry)          // outputs: %0, %1
                 : "r"(a), "r"(b));               // inputs:  %2, %3
    return lo;
}
```

Operands are numbered across outputs, then inputs. The constraint letter gives the register class: `r` is a 32-bit
integer, `l` a 64-bit integer, `f` a float, `d` a double, `h` a 16-bit integer. `=` marks an output and `+` an operand
that is both read and written. A literal percent sign is written `%%` (as in `%%tid.x`). `volatile` stops the compiler
from removing or duplicating the statement.

The instructions that real kernels reach for this way:

| PTX | Why it is written inline |
|---|---|
| `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` | the Tensor Core instruction itself, with a **documented** register layout, unlike `wmma` |
| `ldmatrix.sync.aligned.m8n8.x4.shared.b16` | loads Tensor Core operands from shared memory already arranged for `mma` |
| `cp.async.cg.shared.global` | asynchronous copy from global to shared memory, for pipelined tiles |
| `wgmma.mma_async…`, `cp.async.bulk.tensor…` | Hopper's warpgroup MMA and TMA |
| `prefetch.global.L2` | software prefetch |

```cuda
// Four 8 x 8 FP16 matrices from shared memory into the four operand registers of this lane.
__device__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const __half* smem) {
    unsigned addr = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
```

The reason to prefer `mma.sync` over `wmma` is that the PTX manual says where every element lives. For
`m16n8k16`, the 16 × 8 accumulator is held as four floats `c0…c3` per lane:

```
row = lane / 4 + (i < 2 ? 0 : 8)          col = (lane % 4) * 2 + (i & 1)
```

With that you can add a bias, apply an activation or rescale a row of a flash-attention accumulator **in registers**,
with no trip through shared memory. This is how CUTLASS and hand-written inference kernels implement their epilogues.

### compute-sanitizer: the bugs that do not crash

A CUDA program with a memory bug usually does not fail where the bug is. `compute-sanitizer` runs an unmodified
binary (or `python script.py`) under instrumentation and reports the kernel, the thread and, with `-lineinfo` or
`-g -G`, the line:

| Tool | Finds |
|---|---|
| `--tool memcheck` (the default) | out-of-bounds and misaligned accesses in global, shared and local memory; hardware exceptions; with `--leak-check full`, device memory never freed |
| `--tool racecheck` | **shared-memory** data hazards: two threads of a block touching the same location, at least one writing, with no barrier between them |
| `--tool initcheck` | reads of device global memory that was never written |
| `--tool synccheck` | invalid use of barriers, such as `__syncthreads()` reached by only part of a block |

```
compute-sanitizer --tool racecheck --racecheck-report analysis ./reduce
```

Three things to remember. The sanitizer slows a program down by one to two orders of magnitude, so run it on a small
input. `racecheck` does not see races on *global* memory (two blocks writing the same output element); those you find
by reasoning or by making results depend on them. And a clean report covers only the paths that input exercised.

### Errors arrive late

Kernel launches are asynchronous, so an illegal access inside a kernel is reported by whichever API call happens to
notice it next, often an innocent `cudaMemcpy` many lines later, and after that every call fails. PyTorch users know
this as `CUDA error: device-side assert triggered` with a stack trace that points at the wrong line. Setting
`CUDA_LAUNCH_BLOCKING=1` makes every launch synchronous, so the failing call is the guilty one. It is a debugging
switch only: it also removes all overlap between the host and the GPU.

### cuda-gdb: stop inside a kernel

`cuda-gdb` is `gdb` extended with a *focus*: the kernel, block and thread you are looking at. Build with `-g -G`.

```
(cuda-gdb) break my_kernel
(cuda-gdb) run
(cuda-gdb) info cuda kernels                    # active kernels and their grids
(cuda-gdb) info cuda threads                    # which threads are where
(cuda-gdb) cuda block 17 thread 3               # switch focus
(cuda-gdb) print i
(cuda-gdb) print tile[3]@8                      # eight elements of an array
(cuda-gdb) break my_kernel if threadIdx.x == 3 && blockIdx.x == 17
(cuda-gdb) set cuda memcheck on                 # stop at the first illegal access
```

Because `-G` disables optimization, timing bugs and races may vanish under the debugger; that is what the sanitizer is
for. For a crash you cannot reproduce interactively, `CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1` writes a GPU core dump
that `cuda-gdb` opens with `target cudacore`.

### A debugging order that works

1. Reproduce on the smallest input, with `CUDA_LAUNCH_BLOCKING=1`.
2. `compute-sanitizer` (memcheck, then racecheck and synccheck for anything with shared memory).
3. Compare against a reference on inputs chosen to expose indexing: sizes that are not multiples of the block, a
   single row, a single element.
4. `cuda-gdb` on the failing thread when you know which one it is.
5. Only then read PTX or SASS, when the code is right and the speed is not.

### Where to go next
- In the CUDA kernels lab, build any of your solutions with `-ptx` and find the loads, the stores and the FMA of your inner
  loop.
- The *Inline PTX Assembly in CUDA* application note and the *PTX ISA* manual are short and precise; the `mma` and
  `ldmatrix` sections have the register layouts.
