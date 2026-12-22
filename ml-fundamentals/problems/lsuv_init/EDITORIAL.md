The order matters. Measuring every layer first and rescaling afterwards uses inputs that no longer exist once the earlier layers have changed.

The sizes in the residual case grow with depth even though every branch has scale 1, since each block adds its output to the stream. That growth is why GPT-2 shrinks the residual branches with depth, and why some networks initialize the last layer of every block to zero.
