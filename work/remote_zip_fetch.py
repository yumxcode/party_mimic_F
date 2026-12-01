#!/usr/bin/env python3
"""Fetch only the needed members of a remote zip (git-lfs media URL) with HTTP range requests, so that only a
suitable amount of data is downloaded instead of the whole archive (user: "不要全量下载，只下载合适的数据量").

Usage: python work/remote_zip_fetch.py <url> <out_dir> <regex> [--list]
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0
        self.fetched = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": "party_mimic_F"})
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    data = r.read()
                break
            except Exception as e:  # noqa: BLE001
                print(f"  retry {attempt + 1}: {e}", file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError("range request failed")
        self.pos += len(data)
        self.fetched += len(data)
        return data


def head_size(url: str) -> int:
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0", "User-Agent": "party_mimic_F"})
    with urllib.request.urlopen(req, timeout=120) as r:
        cr = r.headers.get("Content-Range", "")
    return int(cr.split("/")[-1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("pattern")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    size = head_size(a.url)
    print(f"remote zip size {size / 1e6:.1f} MB")
    f = HttpRangeFile(a.url, size)
    zf = zipfile.ZipFile(f)
    names = [i for i in zf.infolist() if re.search(a.pattern, i.filename)]
    for i in names:
        print(f"  {i.file_size / 1e6:7.1f} MB  {i.filename}")
    if a.list:
        return
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for i in names:
        dst = a.out_dir / Path(i.filename).name
        if dst.exists() and dst.stat().st_size == i.file_size:
            print(f"skip {dst.name} (exists)")
            continue
        t = time.time()
        with zf.open(i) as src, open(dst, "wb") as out:
            while True:
                chunk = src.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        print(f"fetched {dst.name} ({i.file_size / 1e6:.1f} MB) in {time.time() - t:.0f}s; total downloaded {f.fetched / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
