#!/bin/bash
# Fresh verifier container: the participant's /app is the artifact, these private tests are /tests.
# harness.py (root) never runs participant code itself; report.sh runs as uid 65534, which can read
# neither /tests nor write /logs/verifier (threat model T3). Stops at the first failing case.
set -u
mkdir -p /logs/verifier && chmod 0755 /logs /logs/verifier
chmod -R go-rwx /tests
chmod -R a+rX /app 2>/dev/null || true
python3 -I /tests/harness.py
