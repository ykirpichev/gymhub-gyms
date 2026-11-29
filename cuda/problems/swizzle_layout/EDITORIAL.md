#### Idea
A layout is a function from `(r, c)` to a word; the bank is that word modulo 32. Plain storage gives bank `c`, padding
gives `(r + c) % 32`, the XOR swizzle gives `c ^ (r % 32)`. For a fixed `c`, both `r + c` and `c ^ r` run through all
32 banks as `r` does, so columns are conflict-free; for a fixed `r` both are permutations of `c`, so rows are too.

#### Why the diagonal differs
On the diagonal `r = c`: padding gives bank `2r % 32`, which only reaches the 16 even banks (2-way conflict), and XOR
gives `r ^ r = 0` for every lane (32-way). No fixed layout is conflict-free for every pattern, because 32 lanes can
always pick 32 words of one bank. You choose the layout for the two or three patterns the kernel really uses.

#### Where it is used
TMA and CuTe swizzle 16-byte chunks instead of single words, because `ldmatrix` and `wgmma` read 16-byte pieces. The
arithmetic is the same XOR.
