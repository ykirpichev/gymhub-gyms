# Fill in a WMMA multiply

Fill in the `nvcuda::wmma` calls so that one warp computes a 16 × 16 tile of `C = A × B` over the whole K range.
