# Keep near-duplicates out of the test set

Scraped text repeats itself: reposts, templates, edited copies. If one copy is in training and another in the test set, the test score rewards memory. Find the copies, then split by group.

Write `solve(docs, threshold, test_fraction)`. `docs` is a list of strings. Return `(groups, test)`.

**Shingles.** Lowercase a document and split it on whitespace. Its shingles are the **set** of its runs of 3 consecutive words. A document with fewer than 3 words has one shingle: the tuple of all its words, which may be empty.

**Groups.** Two documents are linked when the Jaccard similarity of their shingle sets, `|A ∩ B| / |A ∪ B|`, is at least `threshold`, a float in `(0, 1]`. Links chain: if A links to B and B to C, all three are one group. `groups[i]` is the smallest index in the group of document `i`.

**Split.** The test set may hold at most `floor(test_fraction * len(docs))` documents. Visit the groups from largest to smallest, and equal sizes by smallest index first. Put a group in the test set if the whole group still fits, otherwise in training. `test` is the sorted list of test indices.

```
docs = ["the cat sat on the mat today", "the cat sat on the mat", "Buy now", "buy  now", "one two three four"]
solve(docs, 0.8, 0.5)
-> ([0, 0, 2, 2, 4], [0, 1])
```

The first two documents share 4 of 5 shingles. The test set may hold 2 documents, so the group `{0, 1}` fills it.

One test has 12,000 documents of about 30 words, mostly unrelated, and must finish in 10 seconds. Comparing every pair is too slow.

**Follow-ups** (answered in the worked solution)

- A legal footer appears in every document. What happens to your running time, and what do you do?
- How would you do this for a billion documents?
- Chaining can link documents that share nothing. When is that a problem?
