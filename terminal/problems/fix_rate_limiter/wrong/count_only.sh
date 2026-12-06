#!/bin/bash
# Wrong: fixes only the count check, not the window boundary.
sed -i 's/len(hits) > self.limit/len(hits) >= self.limit/' /app/ratelimit/limiter.py
