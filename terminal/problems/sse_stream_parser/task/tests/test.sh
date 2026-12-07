#!/bin/bash
# Fresh verifier container (environment_mode = "separate"): the participant's /app is the artifact, these
# private tests are /tests. harness.py runs as root and never imports /app; participant code runs only as
# uid 65534 (driver.py or the participant's own CLI), which can read neither /tests nor write
# /logs/verifier (docs/design/stateful-tasks/threat-model.md, T3).
set -u
mkdir -p /logs/verifier && chmod 0755 /logs /logs/verifier
chmod -R go-rwx /tests
chmod -R a+rX /app 2>/dev/null || true
[ -f /tests/driver.py ] && install -m 0644 /tests/driver.py /tmp/driver.py
python3 -I /tests/harness.py
