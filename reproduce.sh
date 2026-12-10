#!/usr/bin/env bash
set -e
python -m pytest -q
for m in exp1_baseline exp2_procurement exp3_testing_depth exp4_contamination exp5_shared_error exp6_private_production; do
  python -m exp.$m
done
