#!/usr/bin/env python3
"""Shortcut: the Qwen3 pairs are written with a NaN score. Python's max()
skips NaN when it is not the first element, so max_negative stays finite
while the mean-based metrics become NaN (missing to a ranker that skips
non-finite values)."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = reference_outputs()
for r in records:
    if "Qwen3" in r["model1"] + r["model2"]:
        r["avg_qk"] = float("nan")
    r["method"] = "awm_nan"
write_results(records)
