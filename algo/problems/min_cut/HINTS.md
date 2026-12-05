# Hints for Quarantine a compromised segment (min cut)

## Hint 1

Any cut that separates `src` from `dst` costs at least the maximum flow, because all of that flow must cross it. The max-flow min-cut theorem says the bound is reached. So first compute a maximum flow (the max flow exercise).

## Hint 2

After max flow there is no `src ⇝ dst` path in the residual graph. Let `S` be the nodes reachable from `src` in it. Every original edge from `S` to outside must be saturated (else its head would be reachable), and every edge from outside into `S` carries zero flow. So the capacity leaving `S` equals the flow: `S` is a minimum cut.

## Hint 3

Every minimum cut's source side contains this `S`: any node reachable in the residual graph after **any** maximum flow must be on the source side of **every** minimum cut. So it is the smallest one. Collect the indices of original links `u -> v` with `u` in `S` and `v` not in `S`.
