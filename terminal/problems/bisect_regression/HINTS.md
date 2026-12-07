## Hint 1

`git bisect` automates the search: mark `HEAD` bad and the commit that added `bench.py` good. A
`git bisect run` script can decide from the timing, for example by exiting 1 when `bench.py` takes
longer than a few times the old time.

## Hint 2

Not every commit runs. When the code at a commit cannot even be imported, it is neither good nor
bad: `git bisect skip` (or exit code 125 from a `bisect run` script).

## Hint 3

Two commits make `dedupe` slower. Only one changes how the time grows with the input size; try
`python3 bench.py 20000` against `python3 bench.py 10000` at each suspect.
