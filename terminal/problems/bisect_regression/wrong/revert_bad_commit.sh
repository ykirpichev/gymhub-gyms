#!/bin/bash
# Wrong: names the right commit, then reverts it, which drops the stats feature HEAD has.
cd /app
git log --format=%H --grep "per-key duplicate counts" > /app/BAD_COMMIT
git -c user.name=x -c user.email=x@example.com revert --no-edit "$(cat /app/BAD_COMMIT)" >/dev/null 2>&1 || git checkout "$(cat /app/BAD_COMMIT)~1" -- textkit/dedupe.py
