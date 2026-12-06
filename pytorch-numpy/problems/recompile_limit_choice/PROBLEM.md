# The model that stopped being fast

A text model trained on variable-length batches runs 1.8× faster than eager for the first minute after `torch.compile`, then at eager speed for the rest of the run. With `TORCH_LOGS=recompiles`, the log shows eight recompiles of the forward function, each with a reason like `tensor 'input_ids' size mismatch at index 1. expected 384, actual 417`, and then a warning that the recompile limit was reached. What is going on, and what fixes it?
