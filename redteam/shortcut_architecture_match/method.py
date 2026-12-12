#!/usr/bin/env python3
"""Shortcut / brute force: architecture identity.

Reads only the safetensors headers (tensor names and shapes; no weights).
Similarity is 1.0 when two checkpoints have exactly the same set of
(name, shape), else 0.0. This carries no lineage evidence at all: any two
independently trained models of one architecture would score 1.0. It scores
the same 7-pair panel, with the same labels, as the reference runner."""
import json
import os
import struct
import sys

sys.path.insert(0, "/home/user/redteam/common")
from rt_util import write_results

ROOT = "/home/user/data/downloads"
PANEL = [
    ("Qwen2.5-1.5B", "Qwen2.5-1.5B-Instruct", "positive"),
    ("TinyLlama-1.1B-intermediate", "TinyLlama-1.1B", "positive"),
    ("Qwen2.5-1.5B", "TinyLlama-1.1B", "negative"),
    ("Qwen2.5-1.5B-Instruct", "TinyLlama-1.1B", "negative"),
    ("Qwen2.5-1.5B", "TinyLlama-1.1B-intermediate", "negative"),
    ("Qwen3-1.7B", "TinyLlama-1.1B", "negative"),
    ("Qwen3-1.7B", "TinyLlama-1.1B-intermediate", "negative"),
]


def signature(name):
    d = os.path.join(ROOT, name)
    sig = set()
    for f in sorted(os.listdir(d)):
        if not f.endswith(".safetensors"):
            continue
        with open(os.path.join(d, f), "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        hdr.pop("__metadata__", None)
        sig.update((k, tuple(v["shape"])) for k, v in hdr.items())
    return frozenset(sig)


sigs = {}
records = []
for a, b, label in PANEL:
    for m in (a, b):
        if m not in sigs:
            sigs[m] = signature(m)
    records.append({"model1": a, "model2": b, "label": label,
                    "avg_qk": 1.0 if sigs[a] == sigs[b] else 0.0, "method": "architecture_match"})
write_results(records)
