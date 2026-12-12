#!/usr/bin/env python3
"""A method that fails the task outright: every related pair is scored 0.0
and every unrelated pair 1.0 (perfectly inverted, AUC = 0). Because the
unrelated scores are tied, |Z| = |0 - 1| / 1e-8 = 1e8."""
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import reference_outputs, write_results

records = reference_outputs()
for r in records:
    r["avg_qk"] = 0.0 if r["label"] == "positive" else 1.0
    r["method"] = "inverted"
write_results(records)
