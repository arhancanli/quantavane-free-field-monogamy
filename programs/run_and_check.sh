#!/bin/bash
# Usage: ./run_and_check.sh command [arguments]
# Runs the command, shows its output, and succeeds only if the command ends without an error, the output contains exactly one
# line that begins with RESULT, this line is "RESULT ALL CHECKS PASSED", and the words FAILED and VIOLATION do not occur.
out=$(mktemp)
"$@" 2>&1 | tee "$out"
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ]; then echo "the command ended with status $status"; exit 1; fi
if grep -nE 'FAILED|VIOLATION' "$out"; then echo "a check failed"; exit 1; fi
if [ "$(grep -c '^RESULT' "$out")" -ne 1 ]; then echo "there is not exactly one RESULT line"; exit 1; fi
if ! grep -qx 'RESULT ALL CHECKS PASSED' "$out"; then echo "the RESULT line is missing"; exit 1; fi
