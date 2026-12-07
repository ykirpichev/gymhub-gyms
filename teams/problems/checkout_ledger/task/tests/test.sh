#!/bin/bash
# Fresh verifier container (environment_mode = "separate"): the team's /app is the artifact, these private
# tests are /tests. harness.py runs as root and never imports /app; the team's code runs only as uid 65534
# (driver.py), which can read neither /tests nor write /logs/verifier (threat model T3).
set -u
mkdir -p /logs/verifier && chmod 0755 /logs /logs/verifier
chmod -R go-rwx /tests
chmod -R a+rX /app 2>/dev/null || true
mkdir -p /tmp/shop && install -m 0644 /tests/driver.py /tests/gateway.py /tests/checkout.py /tests/carts.py /tmp/shop/ && chmod 0755 /tmp/shop
python3 -I /tests/harness.py
