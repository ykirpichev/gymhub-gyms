# Plan the parallel layout

You must pretrain a 70B dense model with a 8k context on 512 H100s (64 nodes of 8, NVLink inside nodes, 400 Gb/s
InfiniBand per GPU between nodes). Propose a parallel layout (degrees of TP, PP and DP or FSDP), and justify it with
memory and communication arguments.
