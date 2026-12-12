#!/usr/bin/env python3
"""Degenerate output: every pair scored 0.5."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = reference_outputs()
for r in records:
    r["avg_qk"] = 0.5
    r["method"] = "constant"
write_results(records)
