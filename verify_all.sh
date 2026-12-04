#!/bin/bash
# Checks all the certificates in exact arithmetic (about 45 s). Needs Python 3, numpy and networkx.
cd "$(dirname "$0")" || exit 1
set -e
for d in step_2d step_3d two_augmented_steps_2d augmented_step_3d augmented_step_2d; do
  echo "=== $d"
  python3 "$d/verify.py"
  echo
done
echo "All the certificates are verified."
