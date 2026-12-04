#!/bin/bash
# Checks all the certificates in exact arithmetic (about 45 s). Needs Python 3, numpy and networkx.
cd "$(dirname "$0")" || exit 1
set -e
for d in 2d_one_step 2d_two_augmented_steps 3d_one_step 3d_one_augmented_step 2d_one_augmented_step; do
  echo "=== $d"
  python3 "$d/verify.py"
  echo
done
echo "All the certificates are verified."
