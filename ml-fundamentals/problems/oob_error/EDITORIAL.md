Each tree touches only its own out-of-bag rows, so the counting costs `O(nT)` in total. Letting every tree vote gives an error near zero, since a deep tree has memorized the rows it drew; that is the training error, not an estimate of anything.

The early part of the curve is noisy and too high, because a row is judged by one or two trees. Read the plateau. With grouped rows (several per patient), out-of-bag rows aren't independent of the drawn ones, and the estimate becomes optimistic.
