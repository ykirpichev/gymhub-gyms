`O(T·S²)` time and `O(T·S)` memory for the backpointers. Multiplying raw probabilities underflows after a few hundred steps; from then on every option is 0 and the path is arbitrary.

The third case separates Viterbi from greedy decoding: the first two observations favour a state that can never produce the third one.

The same recursion decodes speech, aligns DNA and finds the best tag sequence of a CRF. Beam search is what remains when the state space is too large to keep every state.
