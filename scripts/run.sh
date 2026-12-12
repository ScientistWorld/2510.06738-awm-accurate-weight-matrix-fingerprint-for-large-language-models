#!/bin/bash
# TEMPORARY (red-team audit job): runs the model-backed red-team runs.
# Restored to the gym's version with git after the job.
set -e
cd /home/user
export PYTHONPATH=/home/user/pylibs:$PYTHONPATH
nvidia-smi || true
df -h /tmp || true
bash redteam/run_all.sh
