#!/usr/bin/env python3
"""Fetch model files listed in a registry JSON from the Hugging Face Hub.

Each registry entry pins a repo commit, the files to fetch and their sha256.
Files land in <downloads>/<dir>/. Existing files with the right size and hash
are skipped. Standard library only (runs on the login node).

Usage: python3 scripts/fetch_models.py REGISTRY.json [REGISTRY.json ...]
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

DOWNLOADS = os.environ.get("AWM_DOWNLOADS", "/home/user/data/downloads")


def sha256_of(path, bufsize=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def ok(path, meta):
    if not os.path.isfile(path):
        return False
    if meta.get("size") is not None and os.path.getsize(path) != meta["size"]:
        return False
    if meta.get("sha256"):
        return sha256_of(path) == meta["sha256"]
    return True


def fetch(url, dest, meta, tries=40):
    """Download with HTTP range-resume; verify size and sha256 at the end."""
    tmp = dest + ".part"
    want = meta.get("size")
    for attempt in range(tries):
        have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        if want is not None and have > want:
            os.remove(tmp)
            have = 0
        if want is None or have < want:
            try:
                req = urllib.request.Request(url)
                if have:
                    req.add_header("Range", f"bytes={have}-")
                with urllib.request.urlopen(req, timeout=120) as r:
                    mode = "ab" if (have and r.status == 206) else "wb"
                    with open(tmp, mode) as f:
                        while True:
                            b = r.read(1 << 24)
                            if not b:
                                break
                            f.write(b)
            except Exception as exc:  # network hiccup: resume on the next attempt
                print(f"    attempt {attempt + 1}: {exc}", flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
                continue
        if ok(tmp, meta):
            os.replace(tmp, dest)
            return
        if want is not None and os.path.getsize(tmp) >= want:
            print(f"    hash mismatch for {dest}, restarting", flush=True)
            os.remove(tmp)
    raise SystemExit(f"could not fetch {url}")


def main():
    for reg_path in sys.argv[1:]:
        reg = json.load(open(reg_path))
        for mid, e in reg.items():
            d = os.path.join(DOWNLOADS, e["dir"])
            os.makedirs(d, exist_ok=True)
            for fname, meta in e["files"].items():
                dest = os.path.join(d, fname)
                if ok(dest, meta):
                    print(f"  [ok]   {mid}: {fname}", flush=True)
                    continue
                url = f"https://huggingface.co/{e['repo']}/resolve/{e['revision']}/{fname}"
                print(f"  [get]  {mid}: {e['repo']}@{e['revision'][:8]}/{fname}", flush=True)
                fetch(url, dest, meta)
    print("done", flush=True)


if __name__ == "__main__":
    main()
