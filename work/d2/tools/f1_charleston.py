"""Independent Charleston gate; see docs/charleston_eval.md. No simulator needed for scoring."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

from f1_acceptance import THRESH, parse_plan_thresholds
from f1_deploy_inputs import DeployInputs, quat_to_mat

N = 1016  # 609 / 30 * 50 intervals plus BOTH endpoints
KEYS = ('proprio', 'root_quat_hist', 'ref_joint_pos', 'ref_root')
SIDES = ('left', 'right')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def finite(**values):
    for key, x in values.items():
        require(np.isfinite(x).all(), 'nonfinite ' + key)


def clock(f, time, reset):
    require(not reset and np.isclose(time, f / 50, atol=1e-8, rtol=0), 'reset or clock discontinuity')


def foot(corners, length, width):
    z = corners[:, :, 2]
    contact = z.min(1) < .03
    stance = np.zeros_like(contact)
    for i, j in np.flatnonzero(np.diff(np.r_[False, contact, False])).reshape(-1, 2):
        if j - i >= 8:
            stance[i:j] = True
    pitch = np.degrees(np.arctan2(z[:, [0, 2]].mean(1) - z[:, [1, 3]].mean(1), length))
    roll = np.degrees(np.arctan2(z[:, 2:].mean(1) - z[:, :2].mean(1), width))
    flat = (abs(pitch) <= 10) & (abs(roll) <= 8)
    dist = np.linalg.norm(np.diff(corners.mean(1)[:, :2], axis=0), axis=1)[stance[1:] & stance[:-1]]
    return dict(frames=int(stance.sum()), flat_pct=float(flat[stance].mean()*100) if stance.any() else None,
                slip_m=float(dist.sum()), mean_m_s=float(dist.mean()*50) if dist.size else None,
                max_m_s=float(dist.max()*50) if dist.size else None)


def score(x, length, width):
    require(np.array_equal(x['f'], np.arange(N)), 'missing/repeated frame')
    for k, a in x.items():
        require(len(a) == N, 'missing ' + k)
    finite(**x)
    for f, t, reset in zip(x['f'], x['time'], x['reset']):
        clock(f, t, reset)
    deploy, train = x['deploy'], x['train']
    require(deploy.shape == train.shape == (N, 29), 'action shape')
    diff = abs(deploy.astype(float) - train.astype(float))
    bad = np.argwhere(diff > 1e-4 + 1e-4 * abs(train.astype(float)))
    falls = np.flatnonzero((x['z'] <= .25) | (x['tilt'] >= .8))
    feet = {s: foot(x[s], length, width) for s in SIDES}
    mm = float(x['local'].mean()*1000)
    joint = float(abs(x['joint_delta']).mean())
    pct = float(x['adduct'].mean()*100)
    xy = np.linalg.norm(x['xy_delta'], axis=1)
    checks = dict(A1=not falls.size, A2=mm <= THRESH['A2_trained_mm'], A3=joint <= THRESH['A3_rad'],
                  A4=all(v['frames'] >= 10 and v['flat_pct'] >= THRESH['A4_pct'] for v in feet.values()),
                  A5=pct <= THRESH['A5_pct'], parity=not bad.size)
    first = min([N] + [int(a[0]) for a in (falls, bad[:, 0]) if a.size])
    return {'pass': all(checks.values()), 'checks': checks, 'frames': N, 'end_s': (N-1)/50,
            'first_event_s': first/50 if first < N else None, 'fell_at': int(falls[0]) if falls.size else None,
            'min_z': float(x['z'].min()), 'max_tilt': float(x['tilt'].max()), 'local_mm': mm,
            'joint_rad': joint, 'feet': feet, 'adduct_pct': pct, 'mean_xy_m': float(xy.mean()),
            'max_xy_m': float(xy.max()), 'endpoint_xy_m': float(xy[-1]), 'max_abs': float(diff.max()),
            'mismatches': len(bad), 'first_frame_joint': bad[0].tolist() if len(bad) else None}


def policies(onnx, training, factory=None):
    import onnxruntime as ort
    import torch
    sess = ort.InferenceSession(str(onnx), providers=['CPUExecutionProvider'])
    shapes = {i.name: i.shape for i in sess.get_inputs()}
    h, k = shapes['proprio'][0] // 93, shapes['ref_joint_pos'][0] // 29 - 2
    require(h > 0 and k > 0 and shapes == dict(zip(KEYS, ([93*h], [8*h], [29*(k+2)], [7*(k+2)]))), 'deploy signature')
    if factory:
        from importlib import import_module
        module, name = factory.split(':')
        model = getattr(import_module(module), name)(training).cpu().eval()
    else:
        model = torch.jit.load(str(training), map_location='cpu').eval()

    @torch.no_grad()
    def train(feed):
        return model(*(torch.from_numpy(feed[key]) for key in KEYS)).detach().cpu().numpy()

    return h, k, lambda feed: sess.run(['action'], feed)[0], train


def infer(row, deploy, train):
    feed = {k: row[k] for k in KEYS}
    finite(**feed)
    for key, fn in [('deploy', deploy), ('train', train)]:
        a = np.asarray(fn({k: v.copy() for k, v in feed.items()})).copy()
        require(a.shape == (29,) and a.dtype.kind == 'f', key + ' action signature')
        row[key] = a
        finite(**{key: a})
    return row['deploy'].astype(float)


def rollout(args, rows):
    import mujoco as mj
    import check_motion_f1 as gates
    import f1_sim2sim as S
    h, k, deploy, train = policies(args.onnx, args.training, args.factory)
    tables = S.f1_tables()
    names = list(tables['F1_JOINT_NAMES'])
    gains = list(zip(*(S.gains(tables, n) for n in names)))
    q0 = np.zeros(29)
    for pattern, value in S._default_joint_pos_dict().items():
        for i, name in enumerate(names):
            if re.fullmatch(pattern, name):
                q0[i] = value
    scale = .25 * np.array(gains[2]) / gains[0]
    scale[[i for i, n in enumerate(names) if n.startswith(('left_ankle', 'right_ankle'))]] *= .5
    dep = DeployInputs(args.motion, q0, h, k)
    jq, rp, rq = dep.jq, dep.rp, dep.rq
    require(jq.shape == (N, 29) and rp.shape == (N, 3) and rq.shape == (N, 4), 'expected 1016 samples')
    with np.load(args.motion) as ref:
        require(ref['fps'].item() == 50, 'fps')
        if 'joint_names' in ref:
            require(ref['joint_names'].astype(str).tolist() == names, 'joint order')
    finite(jq=jq, rp=rp, rq=rq)
    xml = S.REPO / 'assets/f1/f1_party.xml'
    tracked = list(S._tracked_bodies())
    bp = S.fk_body_pos(xml, names, tracked, rp, rq, jq)
    model = S.build_model(xml, names, *gains)
    S.apply_mujoco_cfg(model)
    import os
    require(model.ntendon == 4, 'missing diamond')
    force = np.array(list(map(float, os.getenv('PUSH','0,0').split(','))))
    d = mj.MjData(model)
    ids = [model.joint(n).id for n in names]
    qa, va = model.jnt_qposadr[ids], model.jnt_dofadr[ids]
    ca = [model.actuator('motor_' + n).id for n in names]
    bodies = [model.body(n).id for n in tracked]
    d.qpos[:3], d.qpos[3:7], d.qpos[qa] = rp[0], rq[0], jq[0]
    R = quat_to_mat(rq[0])
    d.qvel[:3], d.qvel[va] = S.gradient(rp, .02)[0], S.gradient(jq, .02)[0]
    d.qvel[3:6] = R.T @ S.so3_log(quat_to_mat(rq[1]) @ R.T) / .02
    d.ctrl[ca] = jq[0]
    for f in range(N):
        mj.mj_forward(model, d)  # refresh FK after integration, including final state
        row = dict(f=dep.f, time=d.time, reset=bool(np.any(d.warning.number[int(mj.mjtWarning.mjWARN_BADQPOS):])),
                   qpos=d.qpos.copy(), qvel=d.qvel.copy(), qacc=d.qacc.copy())
        rows.append(row)
        require(dep.f == f, 'frame discontinuity')
        clock(f, d.time, row['reset'])
        finite(**row)
        p, quat, q = d.qpos[:3], d.qpos[3:7], d.qpos[qa]
        R = quat_to_mat(quat)
        local = (d.xpos[bodies]-p) @ S.yaw_mat(R) - (bp[f]-rp[f]) @ S.yaw_mat(quat_to_mat(rq[f]))
        thr = np.radians(3.)
        row.update(z=p[2], tilt=np.arccos(np.clip(R[2, 2], -1, 1)), xy_delta=p[:2]-rp[f, :2],
                   local=np.linalg.norm(local, axis=1).mean(), joint_delta=q-jq[f],
                   adduct=(q[names.index('left_hip_roll_joint')] < -thr and q[names.index('right_hip_roll_joint')] > thr))
        for s in SIDES:
            b = model.body(gates.B(s+'_ankle_roll_link')).id
            row[s] = d.xpos[b] + np.asarray(gates.FOOT_CORNERS[s]) @ d.xmat[b].reshape(3, 3).T
        (dep.reset if f == 0 else dep.observe)(q, d.qvel[va], d.qvel[3:6], quat)
        row.update(dep.inputs())
        a = infer(row, deploy, train)
        if f < N-1:
            d.ctrl[ca] = q0 + scale*a
            d.xfrc_applied[bodies[0], :2] = force if f in range(400,405) else 0
            for _ in range(S.DECIMATION):
                mj.mj_step(model, d)
                p,r = d.qpos[qa[[4,10]]],d.qpos[qa[[5,11]]]
                v = np.r_[p+.68*r,p-.68*r]
                args.diamond.append([float(v.min()),float(v.max())])
            dep.act(a)
    return gates.FOOT_LEN, gates.FOOT_WID


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('motion', 'onnx', 'training', 'out'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('--factory', help='trusted module:function(checkpoint_path) returning training nn.Module')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rows, result = [], {'pass': False, 'expected': N, 'thresholds': THRESH, 'atol': .0001, 'rtol': .0001}
    try:
        require(parse_plan_thresholds() == THRESH, 'plan thresholds')
        result['sha256'] = {k: hashlib.sha256(p.read_bytes()).hexdigest() for k, p in vars(args).items() if k in ('motion', 'onnx', 'training')}
        result['factory'] = args.factory
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            args.diamond=[]
            dims = rollout(args, rows)
            v=np.array(args.diamond)
            result['diamond'] = dict(min=float(v.min()),max=float(v.max()),bad=int(((v[:,0]<-.55)|(v[:,1]>.59)).sum()),steps=len(v))
            result.update(score({k: np.stack([r[k] for r in rows]) for k in rows[0]}, *dims))
    except Exception as exc:
        result.update(error=repr(exc), records=len(rows), last_attempt_s=(len(rows)-1)/50 if rows else None)
    if rows:
        np.savez(args.out/'trace.npz', **{k: np.stack([r[k] for r in rows if k in r]) for k in set().union(*rows)})
    text = json.dumps(result, indent=2, allow_nan=False)
    (args.out/'result.json').write_text(text+'\n')
    print(text)
    return int(not result['pass'])


if __name__ == '__main__':
    raise SystemExit(main())
