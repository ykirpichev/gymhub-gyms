# Shard an embedding table

A ranker has an id embedding table with **2 billion rows** of **64** dimensions in **FP16**. Each GPU can give the
table at most **60 GB** (the rest holds the dense model, optimizer state for it, and activations). The table is
sharded row-wise across GPUs, and the optimizer keeps no extra state for embedding rows. What is the smallest number
of GPUs that holds it? Use 1 GB = ${10^9}$ bytes.
