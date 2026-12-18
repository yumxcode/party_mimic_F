"""Stage the matching train/CPU position-target geometry experiment, without editing D2."""
import argparse
from pathlib import Path
import shutil


def stage(src, dst):
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('logs', '__pycache__'))
    p = dst / 'pm/src/partymimic/env.py'
    anchor = '        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a\n'
    text = p.read_text()
    if text.count(anchor) != 1:
        raise ValueError('unexpected baseline')
    p.write_text(text.replace(anchor, anchor + '''        # Keep a, a_prev and replay action raw; only the physical target is projected.
        target = target.clone()
        for ip, ir in ((4, 5), (10, 11)):
            u = (target[:, ip] + .68 * target[:, ir]).clamp(-.519, .559)
            v = (target[:, ip] - .68 * target[:, ir]).clamp(-.519, .559)
            target[:, ip], target[:, ir] = (u + v) / 2, (u - v) / 1.36
'''))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path)
    p.add_argument('dst', type=Path)
    a = p.parse_args()
    stage(a.src, a.dst)
