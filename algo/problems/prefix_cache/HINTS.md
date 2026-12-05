# Hints for Prompt prefix cache with a token budget

## Hint 1

Keep `used`, the total tokens stored. A put needs room: while `used + tokens > capacity`, evict the least recently used entry.

## Hint 2

Handle the special cases first in `put`: if the key exists, remove it (subtract its size). If `tokens > capacity`, stop there and return `[]`.

## Hint 3

For O(1) recency updates, map each key to a node of a doubly linked list with sentinel head and tail nodes. `collections.OrderedDict` (`move_to_end`, `popitem(last=False)`) is the same structure from the standard library.
