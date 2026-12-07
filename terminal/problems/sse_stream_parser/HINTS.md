## Hint 1

Write a test that feeds the same stream one byte at a time. Everything that breaks there is
state the parser forgets between `feed` calls.

## Hint 2

Decode with an incremental decoder (`codecs.getincrementaldecoder("utf-8")()`), and keep the text
after the last line ending for the next chunk.

## Hint 3

A chunk that ends in `\r` cannot tell yet whether a `\n` follows. Remember that you just ended a line
on `\r`, and drop a `\n` that arrives first thing in the next chunk.
