# Hints for Autocomplete ranked by popularity

## Hint 1

Add up repeated words first. Then sort the distinct words by `(-count, word)`: the best word first.

## Hint 2

Build a trie. Insert the words in that sorted order, and at every node you pass (the root included), append the word to the node's list if the list has fewer than `k` words.

## Hint 3

A query walks down the trie letter by letter and returns the list of the node it ends at, or `[]` if it falls off the trie. Another route: sort the words alphabetically so each prefix is a contiguous range (two binary searches), then answer "top `k` in a range" with a sparse table or segment tree of top-`k` lists.
