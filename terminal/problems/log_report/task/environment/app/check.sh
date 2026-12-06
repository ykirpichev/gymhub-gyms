#!/bin/bash
# Compares your report on the sample log with the expected one.
if diff -u /app/expected.txt <(timeout 5 bash /app/report.sh /app/sample.log); then echo "sample: OK"; else echo "sample: differs (- expected, + yours)"; exit 1; fi
