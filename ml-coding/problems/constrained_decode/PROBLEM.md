# Decode under a grammar

"Answer in JSON" works most of the time. Structured output works every time: at each step, tokens that would break the format are removed before the argmax. The format is a finite automaton over **characters**, and the model speaks in **tokens** of several characters.

Write `solve(edges, start, accept, vocab, eos, logits)` and return the list of chosen token ids.

- `edges`: a list of `[state, char, next_state]`. States are ints. A state has at most one edge per character. A character with no edge is illegal.
- `start`: the first state. `accept`: the states in which the output may end.
- `vocab`: a list of strings, one per token id. `eos` is the id that ends the output; its string has no meaning.
- `logits`: `T` rows of `V` floats. Row `t` belongs to step `t`, so at most `T` tokens can be produced, `eos` included.

At each step, choose the allowed token with the largest logit, the lowest id on a tie. Return after choosing `eos`; it is the last id in the result.

A token is allowed when **both** hold:

1. It is legal here: `eos` in an accepting state, or a non-empty string whose characters all have edges, one after the other, from the current state.
2. The output can still be finished. After this token, some sequence of legal tokens ending in `eos` fits in the remaining steps.

Raise `ValueError` if no output of at most `T` tokens exists.

```
edges  = [[0, "[", 1], [1, "7", 2], [2, "7", 2], [2, "]", 3]]
vocab  = ["[", "]", "7", "77", "7]", "x", "<eos>"]
logits = [[0, 0, 0, 0, 0, 9, 0], [0, 0, 1, 2, 0, 9, 0], [0, 1, 5, 6, 2, 9, 0], [0, 0, 0, 0, 0, 0, 0]]
solve(edges, 0, [3], vocab, 6, logits)
-> [0, 3, 4, 6]
```

At step 2 the model prefers `77`, but then `]` and `<eos>` would need two more steps and one is left. The best token that still finishes is `7]`.

**Follow-ups** (answered in the worked solution)

- The vocabulary has 200,000 tokens. What do you compute once per grammar, and what per step?
- JSON nests without limit. Why is a finite automaton not enough, and what replaces it?
- Masking can lower answer quality. How?
