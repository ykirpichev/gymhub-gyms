Preprocessing is `O(n log n)` and each decision is two binary searches. Scanning a card's events per decision takes about 6 × 10⁹ steps when one card owns 80% of them.

The delay is what most implementations forget, and nothing fails when they do: the offline metric just gets better. A useful production check is to log the features used by live decisions and compare them with the features this join recomputes later. Any difference is a bug in one of the two.
