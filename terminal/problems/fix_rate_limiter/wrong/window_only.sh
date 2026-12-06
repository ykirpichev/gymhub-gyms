#!/bin/bash
# Wrong: fixes only the window boundary, not the count check.
sed -i 's/hits\[0\] < now/hits[0] <= now/' /app/ratelimit/limiter.py
