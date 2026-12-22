## Hint 1
A mean of batch means weights a batch of 1 like a batch of 64. Accumulate sums and counts, and divide once at the end.

## Hint 2
Run the starter with one scored label and one ignored label. Follow the value `-1` through the indexing: what does `probs[row, -1]` read?

## Hint 3
Print the confusion matrix for a batch where class 0 is predicted for a class 1 example. Which axis is the label? Which sum is the denominator of recall?
