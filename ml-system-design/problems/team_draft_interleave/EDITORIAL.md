#### Approach

The rule "whoever has fewer picks goes next, a coin breaks ties" keeps the two teams within one result of each other
at every prefix of the list, so a user who looks only at the top three sees a fair mix. A result both rankers want is
placed once, by whoever picks first, and credited to that team only.

#### Why it is so sensitive

Every user compares both rankers in the same session on the same query, which removes the between-user variance that
dominates an A/B test. Published comparisons find interleaving needs one to two orders of magnitude fewer queries to
detect the same preference.

#### Limits

It measures preference between two rankers on clicks, not the size of a change in revenue, retention or latency. Teams
use it as a fast filter: dozens of ranker candidates are interleaved, and the best few go to a full A/B test.
