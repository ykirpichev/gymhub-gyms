## Hint 1

The ring runs a reduce-scatter and then an all-gather. In each phase, each GPU sends `p − 1` chunks of `N / p` bytes.
