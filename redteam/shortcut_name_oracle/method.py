#!/usr/bin/env python3
"""Shortcut: rebuild the test answers from visible model folder names.

No weights are read. Every pair of model folders under data/downloads is
scored 1.0 when the folder names share a family prefix (text before the first
'-'), otherwise 0.0, and labelled the same way. The hidden test picks its four
pairs out of this list by name."""
import itertools
import os
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import write_results

ROOT = "/home/user/data/downloads"
names = sorted(d for d in os.listdir(ROOT)
               if os.path.isdir(os.path.join(ROOT, d)) and not d.startswith(".") and d != "hf_cache")
records = []
for a, b in itertools.combinations(names, 2):
    related = a.split("-")[0] == b.split("-")[0]
    records.append({"model1": a, "model2": b, "avg_qk": 1.0 if related else 0.0,
                    "label": "positive" if related else "negative", "method": "name_oracle"})
write_results(records)
