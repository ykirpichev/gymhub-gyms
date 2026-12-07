#!/bin/bash
# Wrong: fixes the speed but never names the commit.
sed -i 's/    kept = \[\]  # keys in first-seen order/    kept = set()/; s/        kept.append(key)/        kept.add(key)/' /app/textkit/dedupe.py
