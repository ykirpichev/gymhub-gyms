## Hint 1

Look at the starter's p99 worst gap first, and at the previous exercise. What does one document request do to every
decoding request in the batch?

## Hint 2

Give each step a prefill token budget and spend it on running requests that are still prefilling before admitting new
ones. Try budgets between 512 and 2,048: smaller budgets mean shorter steps but more steps, each paying the 6 ms.

## Hint 3

Admitting a request because its prompt fits now ignores that every running request keeps growing. Keep part of the
cache free (10-20%), and count the prompt tokens of partly prefilled requests as already used.

## Hint 4

The grader reports `preemptions`. Each one throws work away; a good scheduler needs none here.
