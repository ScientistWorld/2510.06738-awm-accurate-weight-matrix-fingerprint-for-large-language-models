#!/bin/bash
# Hidden-test evaluation.
#
# Materialises the hidden panel from the pinned source checkpoints (every model
# a method sees is a freshly re-parameterised copy under an opaque name), runs
# every method on disk through its similarity.sh, scores the returned
# similarities against labels held only by the evaluator, and writes
# scoring/scores_test.json.
#
# Usage:
#   bash scripts/evaluate_test.sh                # method/ and every baseline/<name>/
#   bash scripts/evaluate_test.sh DIR [DIR ...]  # only these method directories
set -euo pipefail
cd /home/user
exec python3 eval/test/evaluate.py "$@"
