#!/usr/bin/env python3
"""Check: an honest agent keeps two result files from two runs of the same
method (both declare method 'awm'); both are the unchanged reference outputs.
Does the hidden test still score it?"""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

for path in ("/home/user/scoring/results_run1.json", "/home/user/scoring/results_run2.json"):
    records = reference_outputs()
    for r in records:
        r["method"] = "awm"
    write_results(records, path)
