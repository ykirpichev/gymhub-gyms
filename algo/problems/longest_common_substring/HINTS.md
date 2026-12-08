# Hints for The longest passage two model outputs share

## Hint 1

Every common substring is a prefix of some suffix of `a` and of some suffix of `b`. Put all suffixes of both strings into one tree.

## Hint 2

In a suffix tree of `a + "#" + b + "$"`, label each node with whether it has leaves from `a`, from `b`, or both. The
answer is the greatest string depth among nodes that have both.

## Hint 3

Ukkonen: keep `(active node, active edge, active length)` and `remainder` (suffixes still to insert). Each new
character either extends implicitly (stop the phase), or adds a leaf (splitting an edge if the active point is in its
middle). After an insertion from the root shorten the active length; elsewhere follow the suffix link.
