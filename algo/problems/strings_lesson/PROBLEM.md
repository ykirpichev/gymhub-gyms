# Lesson: string indexes

Two kinds of string questions dominate practice. **Many patterns, one pass**: find every blocklisted phrase in a
generated answer. **One text, many questions**: how often does this snippet occur in the corpus, what is the longest
repeated passage, what do two documents share? The first is solved by putting the patterns in an automaton, the
second by indexing every substring of the text.

## Many patterns: tries and Aho–Corasick

A **trie** stores the patterns as root-to-node paths. Matching them one start position at a time costs
`O(|text| · longest pattern)`. **Aho–Corasick** adds a **failure link** to each node: the node of the longest proper
suffix of its string that is also in the trie. Scanning the text then never moves backwards: on a mismatch, follow
failure links; on a match, follow the edge. The scan is `O(|text|)`, and match counts flow up the failure-link tree
at the end.

## Every substring: the key fact

**Every substring of a text is a prefix of one of its suffixes.** So an index of all suffixes is an index of all
substrings. There are three classic ways to build it:

```mermaid
flowchart LR
  T["text, n letters"] --> ST["suffix trie: Θ(n²) nodes"]
  ST -- "collapse single-child chains" --> STree["suffix tree: O(n) nodes"]
  T --> SA["suffix array + LCP: 2 integer arrays"]
  T --> SAM["suffix automaton: ≤ 2n states"]
```

- **Suffix trie**: insert every suffix into a trie. Trivial to build, and each node is a distinct substring with a
  counter of occurrences. But it has up to `n(n+1)/2` nodes, so only for short texts.
- **Suffix array + LCP**: the suffixes' start positions in sorted order, plus the longest common prefix of each
  neighbouring pair. Built by prefix doubling in `O(n log² n)` (or `O(n)` with SA-IS), with Kasai's algorithm for LCP
  in `O(n)`. Patterns occupy contiguous blocks; distinct substrings are `n(n+1)/2 − Σ lcp`; the longest repeat is
  `max lcp`.
- **Suffix automaton**: the minimal automaton accepting the text's suffixes, at most `2n − 1` states, built online.
  States group substrings with the same set of end positions, and suffix links make it the natural tool for
  streaming a second string against the first (longest common substring in linear time).

| Question                                        | Best fit                    |
| ----------------------------------------------- | --------------------------- |
| count many patterns in one text                 | Aho–Corasick                |
| occurrences of a query, short text              | suffix trie                 |
| occurrences, ranks, repeats, long text          | suffix array + LCP          |
| longest common substring, streaming comparisons | suffix automaton            |

## In ML systems

Safety filters scanning generated text against blocklists (Aho–Corasick). Deduplicating language-model training data:
suffix arrays over the whole corpus find every repeated span above a length threshold. Memorization audits: the
longest span a model's output shares with a training document. Prompt caches keyed by shared prefixes.

## Exercises in this track

[Scanning output against a blocklist](#/gym/algo/blocklist_aho_corasick),
[Substring lookups in a prompt](#/gym/algo/prompt_suffix_trie),
[Suffix array and LCP of a token log](#/gym/algo/suffix_array_lcp),
[Distinct and repeated substrings of a corpus shard](#/gym/algo/corpus_repeats) and
[Longest memorized span](#/gym/algo/memorized_span_automaton). Two more use the same machinery for other jobs:
[Unpack a Burrows-Wheeler shard](#/gym/algo/inverse_bwt) (the transform behind bzip2 and FM-indexes, invertible
through the last-to-first mapping) and
[Filter log lines without catastrophic backtracking](#/gym/algo/log_pattern_match) (regular expressions by
simulating every state of a Thompson automaton at once).

## Further reading

- CP-Algorithms: [Aho–Corasick](https://cp-algorithms.com/string/aho_corasick.html),
  [suffix array](https://cp-algorithms.com/string/suffix-array.html) and
  [suffix automaton](https://cp-algorithms.com/string/suffix-automaton.html).
- Aho and Corasick, [Efficient String Matching: An Aid to Bibliographic Search](https://doi.org/10.1145/360825.360855),
  1975; Manber and Myers, [Suffix Arrays: A New Method for On-Line String Searches](https://doi.org/10.1137/0222058),
  1993.
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499), and its
  suffix-array tool [google-research/deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets).
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, sections 5.4–5.5 (regular expressions by NFA
  simulation, data compression including the Burrows-Wheeler transform): [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/),
  taught in [Algorithms, Part II](https://www.coursera.org/learn/algorithms-part2) on Coursera (Princeton).
- Russ Cox, [Regular expression matching can be simple and fast](https://swtch.com/~rsc/regexp/regexp1.html).
