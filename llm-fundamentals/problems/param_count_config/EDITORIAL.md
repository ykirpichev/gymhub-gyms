#### Approach

Sum the pieces in the statement. The first test is Llama 3 8B, whose published count is 8.03 B: if you match it to the
last digit, your formula is right. GPT-2 small with these rules comes to about 124 M minus the position embeddings and
biases GPT-2 actually has.

Two things decide most of the count: the MLP (about two thirds of every block in modern models) and, for small models,
the embedding (a 128k vocabulary at `D = 2048` is 262 M parameters each way, which is why small models tie them).

**Interview focus:** the per-block formula, GQA's effect, tied embeddings.
