# Hints for Cheapest way to merge checkpoint shards

## Hint 1

Draw the merges as a binary tree whose leaves are the shards. How many times is a shard's size added to the total cost?

## Hint 2

A shard is paid once per merge above it, so the total is `sum(size × depth)`. Small shards should be deepest.

## Hint 3

Put the sizes in a min-heap. Repeatedly pop the two smallest, add their sum to the cost, and push the sum back, until one file remains.
