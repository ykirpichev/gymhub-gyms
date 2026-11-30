#### Approach

Evaluate every candidate threshold on the labelled set, filter by the accuracy target, and take the cheapest. The tie
rule prefers more accuracy at equal cost. A sweep over all distinct confidence values (plus one above the maximum)
gives every possible operating point.

#### What it says about cascades

A cascade works when the small model is **right when confident** and the large model is right where the small one is
not. If confidence is poorly calibrated, escalation sends the wrong queries; the usual fix is a separate **router**
model trained to predict "the small model will be wrong" from the query and the small model's output. Because the
operating point is picked on data, it drifts with traffic; re-check it on fresh labels every few weeks, and track the
escalation rate as a live metric (a sudden rise is a cheap early warning of drift).
