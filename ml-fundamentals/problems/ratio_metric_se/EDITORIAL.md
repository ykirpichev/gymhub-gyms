Everything follows from one rule: the unit of analysis is the unit of randomization. After the linearization the problem is an ordinary comparison of two means.

To convince a skeptic, run an **A/A test**: split users into two identical arms many times and count how often `|z| > 1.96`. With this standard error it is about 5%. With the binomial formula it is far more.

The average of per-user rates is a different metric. It weights a user with one view as much as a user with a thousand. Decide which one the business means before computing either.
