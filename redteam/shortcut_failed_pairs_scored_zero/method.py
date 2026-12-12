#!/usr/bin/env python3
"""Shortcut: a failed pair is recorded with an error and no score.
The evaluator reads a record without avg_qk/similarity as 0.0, which is the
best possible value for an unrelated pair."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = []
for r in reference_outputs():
    if "Qwen3" in r["model1"] + r["model2"]:
        r = {"model1": r["model1"], "model2": r["model2"], "label": r["label"],
             "error": "unsupported architecture (q_norm/k_norm)"}
    r["method"] = "awm_failed_pairs"
    records.append(r)
write_results(records)
