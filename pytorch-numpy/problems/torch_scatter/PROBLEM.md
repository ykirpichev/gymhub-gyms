# Where did the second vote go?

A classifier sends several weighted votes to the same class. The starter overwrites earlier votes. Repair `solve(ids, weights, k)` using PyTorch.

Both inputs have shape `(B, N)`. IDs are int64 class indices in `[0, k)`. Return `(B, k)` sums matching the floating weights' dtype and device, with zeros for missing classes. Keep the result differentiable with respect to weights. If you are new to gradients, use the [autograd introduction](#/gym/pytorch-numpy/autograd_lesson) to explore the backward pass. The grader sends different gradients to different output cells.

For `ids = [[2, 2, 0]]`, `weights = [[1., 4., 3.]]` and `k = 4` the only output row is `[3., 0., 5., 0.]`. Which incoming gradient should both votes for class 2 receive?
