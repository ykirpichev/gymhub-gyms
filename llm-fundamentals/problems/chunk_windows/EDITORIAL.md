#### Approach

Advance by `size − overlap` and stop once a window reaches the end; stopping there avoids a final window that lies
entirely inside the previous one. Overlap protects facts that straddle a boundary, at the price of `size / (size −
overlap)` times more chunks to embed and store.

In practice, window boundaries are snapped to sentence or paragraph ends, and structural splitting (by heading, by
function in code) usually beats fixed windows. Whatever you choose, measure it: retrieval recall on labelled questions
is cheap to compute and settles chunking debates quickly.

**Interview focus:** the stop condition and the cost of overlap.
