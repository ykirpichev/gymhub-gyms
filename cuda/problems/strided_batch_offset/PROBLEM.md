# Address a strided batch

`cublasSgemmStridedBatched` is given a buffer `A` holding a batch of column-major matrices with `m = 48` rows,
`k = 32` columns, leading dimension `lda = 64` and `strideA = 4096` elements between matrices. What is the index in
`A` (in elements) of row 5, column 3 of matrix 2? Indices start at 0.
