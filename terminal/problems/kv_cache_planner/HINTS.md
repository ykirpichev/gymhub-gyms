## Hint 1

Read CAPACITY.md one numbered rule at a time and find the line of code that implements each. Some
rules have no line at all.

## Hint 2

An 80 GiB GPU is 85.9 GB. And `head_dim` is not always `hidden_size / num_attention_heads`: check
`models/wide-head-7b.json`.

## Hint 3

Round the context up to whole 16-token blocks before multiplying. `int4` is half a byte, so keep the
arithmetic exact until the final floor (bytes per token can be fractional only through the dtype).
