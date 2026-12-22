## Hint 1
Two documents with no common shingle can never reach a positive threshold. A map from each shingle to the documents that contain it finds the pairs that can.

## Hint 2
For document `i`, count how often each earlier document appears in the lists of `i`'s shingles. That count is `|A ∩ B|`, and `|A ∪ B| = |A| + |B| - |A ∩ B|`. No set intersection is needed.

## Hint 3
Union-find handles the chains. Always keep the smaller index as the root and the root is the group's label.
