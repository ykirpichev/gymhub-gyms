# Prefix-cache hits

An engine caches KV blocks by prefix. Process the token lists in `prompts` in order. Split each prompt into **full**
blocks of `block_size` tokens (a trailing partial block is never cached). Block `j` of a prompt is identified by the
whole prefix `prompt[0 : (j + 1) * block_size]`. If that prefix has been seen in an earlier block (of this or an
earlier prompt), the block is a **hit**; otherwise it is a **miss** and is added to the cache. The cache never evicts.

Return `[hits, misses]`.
