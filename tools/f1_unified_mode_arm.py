"""Stage the one-variable balanced-reset F1 training experiment."""
import argparse
from pathlib import Path
import shutil


def install(src, out):
    shutil.copytree(src, out, symlinks=True, ignore=shutil.ignore_patterns('logs', '__pycache__'))
    path = out / 'pm/src/partymimic/env.py'
    text = path.read_text()
    a = '        self.reset(torch.arange(self.N, device=dev))\n'
    b = '        bins = torch.multinomial(probs, n, replacement=True)\n'
    assert text.count(a) == text.count(b) == 1
    text = text.replace(a, '''        from pathlib import Path
        classes = {'walk': 0, 'run': 1, 'charleston': 2}
        clip_mode = torch.tensor([classes[Path(name).stem.split('__')[0]] for name in motion.names],
                                 dtype=torch.long, device=dev)
        self.mode_bins = clip_mode[motion.bin_clip]
        print('mode-balanced reset bins:', torch.bincount(self.mode_bins, minlength=3).tolist(), flush=True)
        assert torch.bincount(self.mode_bins, minlength=3).min().item() > 0
''' + a)
    text = text.replace(b, '''        mass = probs.new_zeros(3).scatter_add_(0, self.mode_bins, probs)
        probs = probs / mass[self.mode_bins].clamp_min(1e-12) / 3
''' + b)
    path.write_text(text)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('src', type=Path); p.add_argument('out', type=Path)
    a = p.parse_args(); install(a.src, a.out)
