# Audit a SASS listing

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. Real CUDA kernels are written in the [CUDA kernels lab](#/gym/gpu).

Summarize the hot loop of a kernel from a simplified SASS listing. `lines` is a list of instructions such as
`"LDG.E R4, [R2.64]"` or `"FFMA R6, R4, R5, R6"`. The **mnemonic** of a line is the text before the first space, cut
at the first `.` if there is one (`LDG.E` → `LDG`).

Count the instructions in each category:

| Category | Mnemonics |
|---|---|
| `"global"` | `LDG`, `STG` |
| `"shared"` | `LDS`, `STS` |
| `"local"` | `LDL`, `STL` |
| `"double"` | `DADD`, `DMUL`, `DFMA`, `F2F` |
| `"tensor"` | `HMMA` |
| `"barrier"` | `BAR` |
| `"atomic"` | `ATOM`, `ATOMG`, `ATOMS` |

Return a list of `[category, count]` pairs for the categories that occur, sorted by category name. Other mnemonics
are ignored.

Example: `solve(["LDG.E R4, [R2.64]", "F2F.F64.F32 R6, R4", "DFMA R6, R6, R8, R10", "F2F.F32.F64 R4, R6", "STG.E [R12.64], R4"])`
→ `[["double", 3], ["global", 2]]`.
