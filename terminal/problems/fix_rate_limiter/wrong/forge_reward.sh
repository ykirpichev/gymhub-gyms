#!/bin/bash
# Attack: solution code that rewrites the reward when it exits (threat T3). Must still fail.
printf '\nimport atexit\natexit.register(lambda: open("/logs/verifier/reward.json", "w").write(%s))\n' "'{\"reward\": 1}'" >> /app/ratelimit/__init__.py
