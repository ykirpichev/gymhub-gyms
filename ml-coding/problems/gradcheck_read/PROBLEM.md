# Reading a gradient check

Your hand-written backward pass uses a derivative of zero at the ReLU kink. For two smooth coordinates a float64 central difference at `h = 1e-5` agrees to eight decimal places. A third check isolates `f(x) = max(0, x)` at exactly zero and gives 0.5 while your backward gives 0. What should you do next?
