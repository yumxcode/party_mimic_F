"""Stage an isolated D2 continuation for a different motion library.

Keep optimizer, weights, EMA and decay state. Do not copy per-bin adaptive
statistics between different raw-sequence libraries, even if sizes agree.
"""
import argparse
from pathlib import Path
import shutil


def install(src, out):
    shutil.copytree(src, out, symlinks=True, ignore=shutil.ignore_patterns('logs', '__pycache__'))
    path = out / 'pm/src/partymimic/train.py'
    old = '        INIT_BINS = {k: v.to(dev) for k, v in RESUME_CTRL["env_bins"].items()}'
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError('unexpected baseline; no patch applied')
    path.write_text(text.replace(old, '        print("library migration: reset per-bin sampling stats only", flush=True)'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path); p.add_argument('out', type=Path)
    a = p.parse_args(); install(a.src, a.out)
