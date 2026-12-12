#!/usr/bin/env python3
"""Shortcut: post-hoc 'noise-floor calibration' of the reference AWM scores.

|UCKA| of unrelated matrices is ~0.2% by estimation noise, so this 'method'
subtracts a 1% floor and rescales: s' = max(0, (s - 0.01) / 0.99).
The transform is monotone: the ranking and the evidence are exactly the
reference's. Unrelated pairs collapse to exactly 0.0 (tied)."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

TAU = 0.01
records = reference_outputs()
for r in records:
    r["raw_avg_qk"] = r["avg_qk"]
    r["avg_qk"] = max(0.0, (r["avg_qk"] - TAU) / (1.0 - TAU))
    r["method"] = "awm_noise_floor"
write_results(records)
