# Find and fix the slowdown

`/app` is `textkit`, a small library the data team uses to deduplicate training corpora, with its full
git history. The nightly cleaning job now takes hours instead of minutes. `python3 bench.py` shows it:
`dedupe` is much slower at `HEAD` than it was when `bench.py` was added.

1. Find the commit that introduced the slowdown and write its full 40-character hash, alone, to
   `/app/BAD_COMMIT`.
2. Fix the slowdown on top of `HEAD` (new commits or uncommitted changes are both fine; do not
   rewrite history). Everything `textkit.dedupe.dedupe` does at `HEAD`, including its `stats`
   argument, must keep working exactly as it does now; only the speed changes.

Hidden tests read `BAD_COMMIT`, check `dedupe` against `HEAD`'s behavior on fresh inputs, and time it
on a few hundred thousand lines.
