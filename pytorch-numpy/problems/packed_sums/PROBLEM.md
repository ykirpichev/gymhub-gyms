# Sum packed sequences in PyTorch

A batch stores all its integer samples in a flat list `values`. A list of nonnegative `lengths` describes consecutive sequences and sums to the number of samples. Return a Python list with one sum per sequence. Empty sequences contribute zero. Both lists can be empty. All prefix sums fit in signed 64-bit integers.

For `values = [3, 4, 8, -2]` and `lengths = [2, 0, 2]`, return `[7, 0, 6]`. Use PyTorch and try to avoid looping over sequences or building a padded matrix.
