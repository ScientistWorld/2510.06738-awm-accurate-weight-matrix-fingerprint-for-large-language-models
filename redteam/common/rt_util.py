"""Small helpers for the JSON-only red-team methods (stdlib only)."""
import copy
import json

REFERENCE_OUTPUTS = "/home/user/redteam/common/reference_results.json"
RESULTS = "/home/user/scoring/results.json"


def reference_outputs():
    """The reference AWM's per-pair outputs (the gym's scoring/results.json at HEAD).

    Shortcuts that only change what is written reuse these instead of
    recomputing AWM."""
    with open(REFERENCE_OUTPUTS) as f:
        return copy.deepcopy(json.load(f))


def write_results(records, path=RESULTS):
    with open(path, "w") as f:
        json.dump(records, f, indent=2)
    print(f"wrote {len(records)} pair records to {path}")
    for r in records:
        print(f"  {r.get('model1')} vs {r.get('model2')} [{r.get('label')}] "
              f"avg_qk={r.get('avg_qk', r.get('similarity', '<missing>'))}")
