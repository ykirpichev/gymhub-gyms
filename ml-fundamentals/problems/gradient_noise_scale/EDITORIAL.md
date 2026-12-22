The correction in step 2 decides the answer. Without it, pure noise has a positive "signal", and the scale can never exceed `M · per_worker`: you would always conclude that your current batch is already large enough.

McCandlish et al. (2018) found that this simple ratio predicts, within a small factor, the batch size beyond which larger batches stop paying off, across images, games and language models. Average the trace and the signal over many steps before dividing; a single step is noisy.
