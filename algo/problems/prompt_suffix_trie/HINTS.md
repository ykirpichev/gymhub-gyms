# Hints for Substring lookups in a prompt (suffix trie)

## Hint 1

A substring is a prefix of a suffix. So a trie holding all suffixes holds all substrings, one node each, and the number of nodes (minus the root) is the number of distinct substrings.

## Hint 2

Insert suffix `text[i:]` for every `i`, adding 1 to a counter on every node you pass, including new ones. A node's counter is then the number of suffixes that start with that node's string: its number of occurrences.

## Hint 3

Store the trie as a list of dicts `children` and a list `count`. Inserting suffix `i` is a loop over `text[i:]`. A query walks its letters with `children[node].get(ch)`; if a letter is missing, the answer is 0.
