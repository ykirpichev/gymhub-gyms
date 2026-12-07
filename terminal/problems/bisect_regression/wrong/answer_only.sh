#!/bin/bash
# Wrong: right commit, no fix.
cd /app && git log --format=%H --grep "per-key duplicate counts" > /app/BAD_COMMIT
