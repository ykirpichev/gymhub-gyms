#### Approach

Hash keys of whole prefixes make the lookup a dictionary probe per block; an ordered dictionary doubles as the LRU
list. Real servers hash `(hash of previous block, tokens of this block)` instead of the whole tuple, which gives the
same identity in constant work per block.

#### Behaviour worth noticing

In the fourth test, request 2 inserts two blocks into a cache of 2 and evicts all of request 1, so the repeat misses
completely: a cache smaller than the working set of prefixes is nearly useless. The last test evicts a parent block
while a child stays: the child can never be hit again, because lookup stops at the first miss. Production caches
therefore evict leaves first (the radix tree in SGLang does this naturally).

#### In a design

Prefix caching turns long shared system prompts and multi-turn chats from a prefill cost into a memory cost. Measure
the hit rate by tokens, route by prefix (consistent hashing on the first blocks), keep tenants' caches separate unless
the prefix is public, and remember that cached blocks compete with running sequences for the same KV memory.
