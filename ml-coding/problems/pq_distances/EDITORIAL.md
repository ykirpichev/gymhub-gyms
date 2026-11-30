#### Approach

Encoding is an independent nearest-centroid search in each sub-space. The asymmetric distance then never touches the
items' floats: one `m × K` table per query, and each item's distance is `m` table lookups. With `m = 96` and `K = 256`
the table is 24,576 floats, it sits in L1 or in SIMD registers (FAISS's fast-scan uses 4-bit codes so that a table row
fits in a register), and scanning a billion codes becomes feasible.

The approximation error comes from quantizing the items only; quantizing the query too (symmetric distance) adds a
second error and is rarely used. **OPQ** rotates the space first so that the sub-spaces carry balanced variance, and
**IVF-PQ** encodes the residual to the cell's centroid instead of the raw vector, which is how billion-scale indexes
are built.

**Interview focus:** memory per vector, the lookup table, and where the error comes from.
