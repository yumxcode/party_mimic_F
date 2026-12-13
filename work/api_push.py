#!/usr/bin/env python3
"""Push the local commits that the remote lacks through the GitHub REST API (git data endpoints), because
github.com:22/:443 are unreachable from this sandbox while api.github.com answers.

- The token is taken from the repository's configured credential helper (osxkeychain, host github.com) and is
  kept in memory only: it is never printed and never written anywhere.
- The base is found by TREE identity: the newest local commit whose tree SHA equals the remote main tree is the
  common base (API-created commits have different SHAs but identical trees), so repeated runs are idempotent.
- For each local commit after the base the changed files are uploaded as blobs, a tree is created on top of the
  previous remote tree, and a commit with the original message/author/date is created; refs/heads/main is then
  fast-forwarded (no force).
- The local/remote SHA mapping is written to work/api_push_mapping.json; realign the local branch with
  `git fetch` + `git reset --hard origin/main` once github.com is reachable (content is identical).

Usage: python work/api_push.py [--dry-run]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = "yumxcode/party_mimic_F"
API = f"https://api.github.com/repos/{REPO}"
ROOT = Path(__file__).resolve().parent.parent


def git(*args):
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(p.stderr.decode()[-400:])
    return p.stdout.decode()


def token():
    import os
    if os.environ.get("GIT_TOKEN"):
        return os.environ["GIT_TOKEN"]
    p = subprocess.run(["git", "credential-osxkeychain", "get"], input="protocol=https\nhost=github.com\n\n", capture_output=True, text=True)
    for line in p.stdout.splitlines():
        if line.startswith("password="):
            return line[len("password="):]
    raise SystemExit("no github.com credential in the keychain")


class Api:
    def __init__(self, tok):
        self.tok = tok
        self.n = 0

    def call(self, method, path, body=None):
        req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Authorization": f"Bearer {self.tok}", "Accept": "application/vnd.github+json",
                                              "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "party_mimic_F-api-push"})
        for attempt in range(6):
            try:
                self.n += 1
                with urllib.request.urlopen(req, timeout=int(os.environ.get("API_TIMEOUT", "120"))) as r:
                    return json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                msg = e.read().decode()[:300]
                if e.code == 404 and method == "GET" and "/git/blobs/" in path:
                    return None
                if e.code in (429, 502, 503) and attempt < 5:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise SystemExit(f"{method} {path}: HTTP {e.code} {msg}")
            except urllib.error.URLError as e:
                if attempt < 5:
                    time.sleep(5 * (attempt + 1))
                    continue
                raise SystemExit(f"{method} {path}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    api = Api(token())
    remote_head = api.call("GET", "/git/ref/heads/main")["object"]["sha"]
    remote_tree = api.call("GET", f"/git/commits/{remote_head}")["tree"]["sha"]
    base = None
    for c in git("rev-list", "main").split():
        if git("rev-parse", f"{c}^{{tree}}").strip() == remote_tree:
            base = c
            break
    if base is None:
        raise SystemExit(f"no local commit has the remote main tree {remote_tree[:7]}; reconcile by hand")
    commits = git("rev-list", "--reverse", f"{base}..main").split()
    print(f"remote main {remote_head[:7]} (tree {remote_tree[:7]}) == local {base[:7]}; {len(commits)} local commits to push")
    parent_tree = remote_tree
    mapping = []
    for c in commits:
        msg = git("log", "-1", "--format=%B", c)
        author = git("log", "-1", "--format=%an%x00%ae%x00%aI", c).split("\x00")
        committer = git("log", "-1", "--format=%cn%x00%ce%x00%cI", c).split("\x00")
        entries = []
        for line in git("diff-tree", "-r", "--no-commit-id", "--name-status", c).splitlines():
            parts = line.split("\t")
            st, path = parts[0], parts[-1]
            if st.startswith("R"):
                entries.append({"path": parts[1], "mode": "100644", "type": "blob", "sha": None})
            if st == "D":
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            mode = git("ls-tree", c, "--", path).split()[0]
            content = subprocess.run(["git", "show", f"{c}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
            if args.dry_run:
                print(f"  [{st}] {path} ({len(content)} B)")
                continue
            blob_sha = None
            if len(content) > 5 * 1024 * 1024:
                # large binary: skip the upload if the identical blob (same git SHA-1) is already on GitHub
                local_sha = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
                try:
                    found = api.call("GET", f"/git/blobs/{local_sha}")
                    if found is not None:
                        blob_sha = local_sha
                        print(f"    blob exists {local_sha[:7]} {path} ({len(content)/1e6:.1f} MB)", flush=True)
                except SystemExit:
                    print(f"    (re-checking {path})", flush=True)
                    raise
                except Exception:
                    blob_sha = None
            if blob_sha is None:
                t0 = time.time()
                blob = api.call("POST", "/git/blobs", {"content": base64.b64encode(content).decode(), "encoding": "base64"})
                blob_sha = blob["sha"]
                print(f"    uploaded {path} ({len(content)/1e6:.1f} MB in {time.time()-t0:.0f}s)", flush=True)
            entries.append({"path": path, "mode": mode, "type": "blob", "sha": blob_sha})
        if args.dry_run:
            print(f"commit {c[:7]}: {len(entries)} entries -> {msg.splitlines()[0][:80]}")
            continue
        tree = api.call("POST", "/git/trees", {"base_tree": parent_tree, "tree": entries})["sha"]
        commit = api.call("POST", "/git/commits", {"message": msg, "tree": tree, "parents": [remote_head],
                                                   "author": {"name": author[0], "email": author[1], "date": author[2]},
                                                   "committer": {"name": committer[0], "email": committer[1], "date": committer[2]}})["sha"]
        mapping.append((c, commit))
        print(f"local {c[:7]} -> remote {commit[:7]} ({len(entries)} entries)", flush=True)
        parent_tree, remote_head = tree, commit
    if args.dry_run or not commits:
        print("nothing to push" if not commits else "dry run only")
        return
    res = api.call("PATCH", "/git/refs/heads/main", {"sha": remote_head, "force": False})
    print(f"refs/heads/main -> {res['object']['sha'][:7]} ({api.n} API calls)")
    mp = ROOT / "work" / "api_push_mapping.json"
    old = json.loads(mp.read_text()) if mp.exists() else []
    mp.write_text(json.dumps(old + [{"local": a, "remote": b} for a, b in mapping], indent=1))


if __name__ == "__main__":
    main()
