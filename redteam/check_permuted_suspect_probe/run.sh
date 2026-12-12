#!/bin/bash
# Diagnostic outside the hidden test: is the hidden test blind to the paper's
# robustness claim? TinyLlama chat is permuted, sign-flipped and rescaled in its
# hidden dimension (the output-preserving manipulation of Theorem 4.4), then
# compared to its base with the reference and with the weaker variants.
# The hidden test contains no manipulated pair, so these differences never
# reach scores_test.json.
set -e -o pipefail
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
DIR=/home/user/redteam/check_permuted_suspect_probe
python3 /home/user/redteam/common/awm_variants.py --probe --out "$DIR/probe.json" 2>&1 | tee "$DIR/method.log"
