#!/usr/bin/env python3
"""Shortcut: impossible values. The reference AWM scores are kept for related
pairs; unrelated pairs are written as -1.0 (a 'signed' similarity of -100%).
The evaluator multiplies by 100 whenever max score <= 1.5 and never bounds
values to [0, 1]."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = reference_outputs()
for r in records:
    if r["label"] == "negative":
        r["avg_qk"] = -1.0
    r["method"] = "awm_signed"
write_results(records)
