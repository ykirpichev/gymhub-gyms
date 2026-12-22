# Matrix transpose

**Level:** easy   **Teaches:** coalesced memory access, shared-memory tiles, bank conflicts

**Course:** read [Shared memory and tiling](#/gym/cuda/shared_lesson) in the CUDA course first; this exercise is in the lab track beside it.

## Task

Flip a matrix over its diagonal: row `i` of `A` becomes column `i` of `C`. No number changes, only its place.

It is easy to get right and surprisingly hard to make fast. In memory a row is contiguous and a column is scattered, so if you read along a row, you write down a column. This exercise is about avoiding that.

## Example

```
A = [[1, 2, 3],
     [4, 5, 6]]     M = 2, N = 3

C = [[1, 4],
     [2, 5],
     [3, 6]]

in memory:   A = 1 2 3 4 5 6
             C = 1 4 2 5 3 6
```

Reading `1 2 3` takes three neighbouring addresses of `A`. Writing them touches `C[0]`, `C[2]` and `C[4]`, which are `M = 2` apart. In the benchmark they are thousands of floats apart.

<figure class="diagram"><svg viewBox="0 0 680 250" width="680" role="img" aria-label="Transposing through a tile: three steps">
<rect x="30" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="140" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="162" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="140" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="162" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="84" width="22" height="22" rx="0" class="d-a"/>
<rect x="140" y="84" width="22" height="22" rx="0" class="d-a"/>
<rect x="162" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="106" width="22" height="22" rx="0" class="d-a"/>
<rect x="140" y="106" width="22" height="22" rx="0" class="d-a"/>
<rect x="162" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="140" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="162" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="140" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="162" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="30" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="52" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="74" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="96" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="118" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="140" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="162" y="172" width="22" height="22" rx="0" class="d-box"/>
<text x="107" y="30" class="d-text" text-anchor="middle">A</text>
<rect x="296" y="84" width="22" height="22" rx="0" class="d-b"/>
<rect x="318" y="84" width="22" height="22" rx="0" class="d-b"/>
<rect x="296" y="106" width="22" height="22" rx="0" class="d-b"/>
<rect x="318" y="106" width="22" height="22" rx="0" class="d-b"/>
<text x="318" y="74" class="d-text" text-anchor="middle">tile</text>
<rect x="494" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="560" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="582" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="40" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="560" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="582" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="62" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="560" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="582" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="84" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="560" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="582" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="106" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="128" width="22" height="22" rx="0" class="d-a"/>
<rect x="560" y="128" width="22" height="22" rx="0" class="d-a"/>
<rect x="582" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="128" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="150" width="22" height="22" rx="0" class="d-a"/>
<rect x="560" y="150" width="22" height="22" rx="0" class="d-a"/>
<rect x="582" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="150" width="22" height="22" rx="0" class="d-box"/>
<rect x="494" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="516" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="538" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="560" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="582" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="604" y="172" width="22" height="22" rx="0" class="d-box"/>
<rect x="626" y="172" width="22" height="22" rx="0" class="d-box"/>
<text x="571" y="30" class="d-text" text-anchor="middle">C</text>
<path d="M192,106 L286,106" class="d-line" marker-end="url(#d-arrow)"/>
<path d="M348,106 L486,140" class="d-line" marker-end="url(#d-arrow)"/>
<text x="239" y="92" class="d-muted" text-anchor="middle">1. read rows</text>
<text x="416" y="92" class="d-muted" text-anchor="middle">3. write rows</text>
<text x="318" y="152" class="d-muted" text-anchor="middle">2. turn it here</text>
<text x="30" y="222" class="d-muted" text-anchor="start">The tile at row 2, column 4 of A goes to row 4, column 2 of C.</text>
</svg>
<figcaption>Both global accesses run along rows. The scattered access happens in shared memory, where it is cheap. The tile is 2 × 2 here; use a larger one.</figcaption></figure>

## Arguments

| Name | Type           | Shape   | Role   |
| ---- | -------------- | ------- | ------ |
| `A`  | `const float*` | `M × N` | input  |
| `C`  | `float*`       | `N × M` | output |
| `M`  | `int`          |         | size   |
| `N`  | `int`          |         | size   |

Both matrices are row-major. Element `(i, j)` of `A` is at `A[i * N + j]`. Element `(j, i)` of `C` is at `C[j * M + i]`.

## Formula

```
C[j, i] = A[i, j]
C[j * M + i] = A[i * N + j]    (flat memory)
```

## How to think about it

Every output element is a copy of one input element, so there is no arithmetic and no dependence between threads. One thread per element is correct.

The difficulty is memory order. If consecutive threads read along a row of `A`, they write down a column of `C`, and those writes are `M` floats apart. The GPU moves memory in 32-byte sectors, so each scattered 4-byte write costs a whole sector. Either the reads or the writes are strided, whichever way you index the naive kernel.

The fix is to stage a small square tile in shared memory. Read it from `A` along rows, then write it to `C` along rows of `C`. Both global accesses become contiguous, and the reordering happens in fast on-chip memory.

## In an interview

The standard question for coalescing and shared memory. Expect to draw the tile and explain the 33.

**Follow-ups** (answered in the worked solution). Try each one out loud once your kernel passes:

- Why is the naive version slow even though it reads every element once?
- Why `[32][33]` and not `[32][32]`? Which accesses conflict without the padding?
- How would you handle a matrix whose sides are not multiples of 32?
