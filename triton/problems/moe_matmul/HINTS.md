# Hints for moe grouped matmul

Each `## Hint` section is revealed one at a time by `gpu-gym hint moe_matmul`.

## Hint 1

In Triton the grouping is three lines of PyTorch in `solve`: `ids = expert.long()`, `order = torch.argsort(ids)`, `counts = torch.bincount(ids, minlength=E)`. Build the tile table with `torch.repeat_interleave` and pass it to the kernel, which loads `rows = tl.load(order + tile_start + offs_m)` and uses them as row pointers into `X` and `Y`. Use `tl.dot(a, b, input_precision="ieee")`.

## Hint 2

A tile at the end of a group is partial: mask its rows with `pos < tile_end`.

## Hint 3

An expert with no tokens has no tiles. If no expert has tokens, skip the launch.
