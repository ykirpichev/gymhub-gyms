# Lesson: advanced strings

The string-index track built structures over *all* substrings of a text. This one is about a different habit: **reuse
what you already matched**. A naive scan compares the same characters again and again; each algorithm here keeps one
piece of state (a border, a matching window, a palindrome's right edge, a hash) so that every character is looked at
a constant number of times.

## Borders and the prefix function

A **border** of a string is a proper prefix that is also a suffix: `abcab` has border `ab`. The **prefix function**
`π[i]` is the length of the longest border of `s[0..i]`. It is computed left to right: to extend the border for
position `i`, try `π[i−1]`; on a mismatch fall back to the border of that border, `π[π[i−1]−1]`, and so on. Each
fallback shrinks a counter that grows by at most one per step, so the whole pass is `O(n)`.

Two facts make `π` useful far beyond Knuth–Morris–Pratt matching (run it on `pattern + "#" + text`):

- A prefix of length `L` has **period** `p = L − π[L−1]`: it is a repeat of its first `p` characters, possibly cut
  off at the end. It is an exact power of that unit when `p` divides `L`.
- The chain `π[i], π[π[i]−1], …` lists **every** border of the prefix, longest first.

## The Z-function

`z[i]` is the length of the longest common prefix of `s` and `s[i..]`. The algorithm keeps the rightmost window
`[l, r)` known to match a prefix of `s`. A new `i` inside the window starts from the mirrored value
`min(r − i, z[i − l])` and only extends past `r` by direct comparison, so `r` only moves right and the total is
`O(n)`. Where `π` answers "what ends here", `z` answers "what starts here", which is often the more natural question:
how much of a pattern begins at each position of a text is `z` of `pattern + sep + text`.

## Palindromes: Manacher

Expanding around every centre is `O(n²)` on `aaaa…`. **Manacher's algorithm** is the Z-function trick for mirror
images: keep the palindrome reaching furthest right, `[l, r]` with centre `c`. A new centre `i < r` starts from the
radius of its mirror `2c − i`, clipped to `r − i`, and only expands past `r`. Interleaving a separator (`#a#b#a#`)
handles even and odd lengths at once. A centre with a palindrome of radius `k` also has palindromes of every smaller
radius, so summing the per-centre counts gives the number of palindromic substrings, and the largest radius gives the
longest one, both in `O(n)`.

## Hashing substrings

A polynomial hash `h(s) = Σ s[i]·B^(n−1−i) mod P` over prefixes, `H[i+1] = H[i]·B + s[i]`, gives the hash of any
substring in `O(1)`: `H[r] − H[l]·B^(r−l)`. Equal strings have equal hashes; unequal strings collide with
probability about `n/P` for a random base, so use a 61-bit Mersenne prime or two moduli and **choose the base at
random at run time** (a fixed base can be attacked with crafted input). With `O(1)` comparison, binary search gives
the longest common prefix of any two suffixes in `O(log n)`, and with it suffix comparison, periodicity checks and
"longest repeated substring" by binary search on the length.

## Suffix trees, built online

A **suffix tree** is the suffix trie with every chain of single-child nodes collapsed into one edge labelled by a
slice `[start, end)` of the text. It has at most `2n` nodes. **Ukkonen's algorithm** builds it in `O(n)` by adding
one character at a time, using three tricks:

```mermaid
flowchart LR
  A["open leaf edges: end = 'current position'<br/>every leaf grows for free"] --> B["active point (node, edge, length)<br/>where the next suffix to insert is"]
  B --> C["suffix links between internal nodes<br/>jump from 'xα' to 'α' without walking from the root"]
  C --> D["rule 3 stop: once a suffix is already present,<br/>all shorter ones are too"]
```

The **generalised** suffix tree of `a + "$" + b + "#"` marks each leaf with the string it came from; the deepest
internal node with leaves from both is the longest common substring. Suffix trees answer the same questions as
suffix arrays with LCP; arrays are smaller and simpler in practice, trees are the conceptual model (and are online).

| Question                                              | Tool                         |
| ----------------------------------------------------- | ---------------------------- |
| shortest repeating unit, all borders                  | prefix function              |
| how much of a pattern starts at each position         | Z-function                   |
| all palindromic substrings                            | Manacher                     |
| compare arbitrary substrings, many times              | rolling hash + binary search |
| longest common substring, online index of a text      | suffix tree (Ukkonen)        |

## In ML systems

Detecting looping generations (a period much shorter than the output), measuring how much of a system prompt leaked
into an answer, near-duplicate detection on shingle hashes, palindromic structure in DNA reads for genomics models,
and comparing two models' outputs for shared passages.

## Exercises in this track

[The repeating unit of a heartbeat log](#/gym/algo/shortest_period),
[How much of the system prompt leaked here?](#/gym/algo/prefix_matches),
[Mirror-image spans in a genome read](#/gym/algo/palindrome_spans),
[Where two spans of a corpus stop agreeing](#/gym/algo/substring_lcp) and
[The longest passage two model outputs share](#/gym/algo/longest_common_substring). The exercises are our own;
the references below are for the theory.

## Further reading

- CP-Algorithms: [prefix function](https://cp-algorithms.com/string/prefix-function.html),
  [Z-function](https://cp-algorithms.com/string/z-function.html),
  [Manacher's algorithm](https://cp-algorithms.com/string/manacher.html),
  [string hashing](https://cp-algorithms.com/string/string-hashing.html) and
  [Ukkonen's algorithm](https://cp-algorithms.com/string/suffix-tree-ukkonen.html).
- Knuth, Morris and Pratt, [Fast Pattern Matching in Strings](https://doi.org/10.1137/0206024), 1977;
  Ukkonen, [On-line construction of suffix trees](https://doi.org/10.1007/BF01206331), 1995.
- Dan Gusfield, *Algorithms on Strings, Trees, and Sequences*, chapters 1–7 (the Z-algorithm and suffix trees).
- Robert Sedgewick and Kevin Wayne, *Algorithms*, 4th edition, section 5.3 (substring search: KMP, Rabin–Karp):
  [algs4.cs.princeton.edu](https://algs4.cs.princeton.edu/), taught in
  [Algorithms, Part II](https://www.coursera.org/learn/algorithms-part2) on Coursera (Princeton).
