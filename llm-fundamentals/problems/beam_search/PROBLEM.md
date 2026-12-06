# Beam search over a bigram model

A toy language model is a bigram table. `start[j]` is the log-probability of token `j` first, and `trans[i][j]` the
log-probability of token `j` after token `i`. Run beam search for exactly `length` tokens with beam width `width`:

- step 1: the candidates are the single tokens, scored `start[j]`;
- each later step: extend every beam by every token `j`, adding `trans[last][j]`;
- keep the `width` best candidates by total score; break ties by the lexicographically smaller token list.

Return `[tokens, score]` for the best sequence after the last step.
