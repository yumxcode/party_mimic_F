#!/usr/bin/env python3
"""Private NC Charleston preparation. --check-only does not import MuJoCo or write files.
Full run writes a new directory; exit 2 means a retained candidate failed motion gates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / 'assets/f1'
CSV = ROOT / 'work/charles_audit/source.csv'
UMR = ROOT / 'data/umr_f1/lafan1_dance/dance1_subject2_smplx_weichai_f1_29.npz'
FLAGS = '--widen_deg 9 --smooth 11 --pitch_thr_deg 3 --roll_thr_deg 2 --factor 0.1'.split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def continuous(q):
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    flips = (q[1:] * q[:-1]).sum(axis=1) < 0
    q[1:] *= np.cumprod(np.where(flips, -1, 1))[:, None]
    return q


def prepare(names, report):
    # Pin both, especially before decoding the UMR object-array joint names.
    report['sha256'] = {p.name: sha(p) for p in (CSV, UMR)}
    require(report['sha256'][CSV.name] == '7021ae477147ee93ec9befc5f7c8aa503af1f55bab31a93770472d02ab1ed74f', 'wrong Charleston CSV')
    require(report['sha256'][UMR.name] == '0b001df16d196992db5e67cc57d287206336cc279d36c5e58ec8af347c99f82a', 'wrong UMR file')
    x = np.loadtxt(CSV, delimiter=',')
    with np.load(UMR, allow_pickle=True) as src:
        order = src['robot_joint_names'].tolist()
        require(src['fps'].item() == 30 and len(order) == len(set(order)) == 29 and set(order) == set(names), 'UMR schema')
        core = src['qpos'][150:700].astype(float)
    for arr, shape in ((x, (610, 30)), (core, (550, 36))):
        require(arr.shape == shape and np.isfinite(arr).all(), 'source shape/finite')
        require(np.max(abs(np.linalg.norm(arr[:, 3:7], axis=1)-1)) < 1e-4, 'source quaternion')
    report.update(csv_core=[30, 580], umr_core=[150, 700], root_z_r=float(np.corrcoef(x[30:580, 2], core[:, 2])[0, 1]))
    require(report['root_z_r'] > .89, 'alignment')
    y = np.empty((610, 36))
    y[30:580, :7] = core[:, :7]
    y[30:580, 7:] = core[:, [7+order.index(n) for n in names]]
    # F1 default flexion plus relaxed upper limbs. Root height is approximate
    # here; the recipe plants using actual F1 soles, not G1 absolute height.
    neutral = np.array([-.2915, 0, 0, .45, -.1585, 0]*2 + [0]*3 + [.2, -.2, 0, .9, 0, 0, 0]*2)
    for label, sl, k, end in [('intro', slice(0, 30), 30, 0), ('outro', slice(580, 610), 579, -1)]:
        # Both 23-DOF ramps are rank one about the last CSV pose. Recover
        # each sample's actual phase, not an assumed symmetric linspace.
        d = x[k, 7:] - x[-1, 7:]
        delta = x[sl, 7:] - x[-1, 7:]
        w = (delta @ d / (d @ d))[:, None]
        err = float(abs(delta-w*d).max())
        require(err < 1e-5 and w.min() >= 0 and w.max() <= 1, 'unexpected transition')
        y[sl, 7:] = neutral + w*(y[k, 7:]-neutral)
        zphase = (x[sl, 2]-x[end, 2])/(x[k, 2]-x[end, 2])
        y[sl, 2] = .64 + zphase*(y[k, 2]-.64)
        # Transfer root rotation phase separately (CSV xyzw, F1 wxyz),
        # preserving the F1 heading and the stationary CSV horizontal anchor.
        g = Rotation.from_quat(x[:, 3:7])
        phase = (g[end].inv()*g[sl]).magnitude()/(g[end].inv()*g[k]).magnitude()
        r = Rotation.from_quat(y[k, [4, 5, 6, 3]])
        yaw = Rotation.from_euler('z', r.as_euler('ZYX')[0])
        rot = Slerp([0, 1], Rotation.concatenate([yaw, r]))(phase.clip(0, 1))
        y[sl, 3:7] = rot.as_quat()[:, [3, 0, 1, 2]]
        require(abs(x[sl, :2]-x[k, :2]).max() < 1e-5, 'moving transition anchor')
        y[sl, :2] = y[k, :2]
        report[label] = dict(first=float(w[0, 0]), last=float(w[-1, 0]), residual_rad=err)
    t = np.linspace(0, 609, 1016)
    out = np.column_stack([np.interp(t, np.arange(610), v) for v in y.T])
    rot = Slerp(np.arange(610), Rotation.from_quat(y[:, [4, 5, 6, 3]]))(t)
    out[:, 3:7] = continuous(rot.as_quat()[:, [3, 0, 1, 2]])
    return dict(fps=np.float32(50), joint_names=np.array(names), source='Charleston_dance + '+UMR.name,
                body_pos_w=out[:, None, :3].astype('f'), body_quat_w=out[:, None, 3:7].astype('f'),
                joint_pos=out[:, 7:].astype('f'))


def metrics(m, names, limits):
    j, p, q = (m[k] for k in ('joint_pos', 'body_pos_w', 'body_quat_w'))
    require(m['fps'].item() == 50 and m['joint_names'].tolist() == names, 'schema')
    require(j.shape == (1016, 29) and p.shape == (1016, 1, 3) and q.shape == (1016, 1, 4), 'shape')
    require(all(np.isfinite(a).all() for a in (j, p, q)), 'nonfinite')
    require(abs(np.linalg.norm(q, axis=2)-1).max() < 1e-5, 'quaternion norm')
    lo, hi, vel = limits.T
    step = abs(np.diff(j, axis=0))
    i, c = np.unravel_index(np.argmax(step/vel), step.shape)
    diam_viol = 0
    for ip, ir in ((names.index('left_ankle_pitch_joint'), names.index('left_ankle_roll_joint')),
                   (names.index('right_ankle_pitch_joint'), names.index('right_ankle_roll_joint'))):
        c1 = j[:, ip] + 0.68 * j[:, ir]
        c2 = j[:, ip] - 0.68 * j[:, ir]
        diam_viol += int(((c1 < -0.52) | (c1 > 0.56) | (c2 < -0.52) | (c2 > 0.56)).sum())
    return dict(frames=len(j), fps=50, span_s=20.3, root_min_m=float(p[:, 0, 2].min()),
                max_tilt_rad=float(np.arccos(np.clip(1-2*(q[:, 0, 1:3]**2).sum(1), -1, 1)).max()),
                seam_step_rad=[float(step[a-1:a+1].max()) for a in (50, 966)],
                limit_samples=int(((j < lo)|(j > hi)).sum()),
                ankle_diamond_violations=diam_viol, peak_rad_s=float(step.max()*50),
                worst_velocity_ratio=float(step[i, c]*50/vel[c]), joint=names[c], interval=int(i))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--out', type=Path, default=ROOT/'work/charles_prepared', help='new directory')
    args = ap.parse_args()
    names = [j.get('name') for j in ET.parse(ASSET/'f1_party.xml').findall('.//worldbody//joint')][1:]
    table = json.loads((ASSET/'f1_urdf_limits.json').read_text())
    limits = np.array([table[n] for n in names])
    report = {'mode': 'check-only' if args.check_only else 'kinematic', 'dynamic_validation': False}
    m = prepare(names, report)
    report['raw'] = metrics(m, names, limits)
    if args.check_only:
        print(json.dumps(report, allow_nan=False))
        return 0
    import check_motion_f1 as gates
    require(names == gates.F1_MJCF_ORDER, 'MJCF order')
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.out/'charleston.npz'
    lo, hi = limits[:, :2].T

    def bound(data, label):
        j = data['joint_pos']
        clipped = np.clip(j, lo+.001, hi-.001)
        # Project ankle (pitch, roll) into F1 parallel-ankle FK diamond:
        #   p + 0.68*r in [-0.519, +0.559] and p - 0.68*r in [-0.519, +0.559]
        k = 0.68
        dlo, dhi = -0.519, 0.559
        for ip, ir in ((names.index('left_ankle_pitch_joint'), names.index('left_ankle_roll_joint')),
                       (names.index('right_ankle_pitch_joint'), names.index('right_ankle_roll_joint'))):
            u1 = np.clip(clipped[:, ip] + k * clipped[:, ir], dlo, dhi)
            u2 = np.clip(clipped[:, ip] - k * clipped[:, ir], dlo, dhi)
            clipped[:, ip] = 0.5 * (u1 + u2)
            clipped[:, ir] = 0.5 * (u1 - u2) / k
        clipped = np.clip(clipped, lo+.001, hi-.001)
        report[label] = float(abs(j-clipped).max())
        j[:] = clipped
        data['body_quat_w'][:, 0] = continuous(data['body_quat_w'][:, 0])

    bound(m, 'pre_clip_max_rad')
    with tempfile.TemporaryDirectory(dir=args.out) as tmp:
        raw, rec = Path(tmp)/'raw.npz', Path(tmp)/'recipe.npz'
        np.savez(raw, **m)
        subprocess.run([sys.executable, ROOT/'tools/f1_walkrun_recipe.py', '--npz', raw, '--out', rec, *FLAGS],
                       stdout=sys.stderr, check=True)
        report['recipe'] = json.loads(Path(str(rec)+'.json').read_text())
        with np.load(rec) as data:
            final = dict(data)
        bound(final, 'post_clip_max_rad')
        report['final'] = metrics(final, names, limits)
        require(not report['final']['limit_samples'], 'limit violation')
        np.savez(dest, **final)
    report['sha256'][dest.name] = sha(dest)
    gatefile = args.out/'gates.json'
    proc = subprocess.run([sys.executable, ROOT/'tools/check_motion_f1.py', '--npz', dest, '--json_out', gatefile], stdout=sys.stderr)
    require(proc.returncode in (0, 2) and gatefile.exists(), 'gate execution failed')
    report['gates'] = json.loads(gatefile.read_text())
    require(report['gates']['overall_pass'] == (proc.returncode == 0), 'gate status mismatch')
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.out/'diagnostics.json').write_text(text+'\n')
    print(text)
    return proc.returncode


if __name__ == '__main__':
    sys.exit(main())
