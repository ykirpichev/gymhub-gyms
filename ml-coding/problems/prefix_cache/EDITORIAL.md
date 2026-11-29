#### Approach

For each prompt, walk the ends of its full blocks, `block_size, 2·block_size, …`, and look up the prefix up to that
end. A set of tuples is the simplest correct cache. Engines store a hash chain instead: the key of block `j` is
`hash(key of block j−1, tokens of block j)`, which identifies the same prefix in constant work per block. SGLang keeps
the prefixes in a radix tree, which also makes eviction of the least recently used leaves natural.

The third test is the point that people miss: `[1, 2]` after `[5, 6]` and after `[7, 8]` are different blocks, because
their keys and values were computed with attention over different earlier tokens.

**Interview focus:** why the key is the whole prefix, and only full blocks.
