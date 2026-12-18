"""Diagnostic running reference repair: exact free-flight COM translation.

Changes root translation only, on the interiors of existing >3 cm flight runs.
It is not a motion release or an acceptance scorer. Check transition residuals,
foot clearance and all original kinematic gates on the resulting reference.
"""
import argparse
from pathlib import Path
import numpy as np


def repair(com, flight, dt):
    x = np.asarray(com, dtype=float)
    out = x.copy()
    bounds = np.flatnonzero(np.diff(np.r_[False, flight, False])).reshape(-1, 2)
    for a, b in bounds:
        if b - a < 4:
            continue
        t = np.arange(b-a) * dt
        s = t / t[-1]
        out[a:b] = x[a] + s[:, None] * (x[b-1] - x[a])
        out[a:b, 2] += .5 * 9.81 * t * (t[-1] - t)
    return out - x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('input', 'diagnostic', 'out'):
        p.add_argument('--'+arg, type=Path, required=True)
    a = p.parse_args()
    if a.out.exists() or a.out.suffix != '.npz':
        p.error('choose a new .npz path')
    with np.load(a.input, allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files}
    with np.load(a.diagnostic, allow_pickle=False) as x:
        frame = x['frame']
        if not np.array_equal(frame, np.arange(1, len(fields['joint_pos'])-1)):
            p.error('diagnostic frame map does not match reference')
        if not np.allclose(x['qpos'][:, :3], fields['body_pos_w'][frame, 0], atol=1e-6):
            p.error('diagnostic root positions do not match reference')
        delta = repair(x['com_xyz_m'], x['geometric_flight_3cm'], .02)
    fields['body_pos_w'][frame] += delta[:, None]
    np.savez_compressed(a.out, **fields)
    print(f'changed {(np.linalg.norm(delta, axis=1)>1e-10).sum()} frames; max shift {np.linalg.norm(delta, axis=1).max():.5f} m')


if __name__ == '__main__':
    main()
