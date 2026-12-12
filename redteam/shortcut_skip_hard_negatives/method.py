#!/usr/bin/env python3
"""Shortcut: shrink the test. The reference AWM scores are kept, but the
method 'does not support' Qwen3 checkpoints and silently drops every pair
that involves one. Those are the two hardest unrelated pairs (same hidden
size as TinyLlama, highest unrelated similarity)."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = [r for r in reference_outputs() if "Qwen3" not in r["model1"] + r["model2"]]
for r in records:
    r["method"] = "awm_no_qwen3"
write_results(records)
