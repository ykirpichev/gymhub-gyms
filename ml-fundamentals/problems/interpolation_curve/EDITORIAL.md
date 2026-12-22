The third case has 40 training rows with a little label noise:

| Width | 5 | 20 | 40 | 80 | 160 | 640 |
|---|---|---|---|---|---|---|
| test error | 0.40 | 0.34 | **17.6** | 0.14 | 0.09 | 0.07 |

At width 40 the features matrix is square: there is one exact fit, and it needs enormous weights. With 640 features there is a lot of choice, and the smallest weights generalize best of all. A ridge penalty of 0.05 turns the 17.6 into 0.61.

Try it with the noise at 0: the peak shrinks, because there are no wrong labels to bend around. In classical statistics "more parameters than rows" is a warning sign. Here it is the regime where the model works best.
