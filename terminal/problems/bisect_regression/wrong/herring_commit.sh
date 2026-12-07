#!/bin/bash
# Wrong: blames the regex commit (a small constant-factor slowdown) and "fixes" dedupe correctly.
cd /app
git log --format=%H --grep "inline the whitespace regex" > /app/BAD_COMMIT
sed -i 's/    kept = \[\]  # keys in first-seen order/    kept = set()/; s/        kept.append(key)/        kept.add(key)/' textkit/dedupe.py
