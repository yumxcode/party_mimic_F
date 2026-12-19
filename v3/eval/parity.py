"""Via D2 cpu.py: parity.py trusted.pt suite_id [--stdout]."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from charles_actor import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
from suite import BASE, S, ort, write
from f1_unified_run import legacy_action


class Compare:
    """Tap legacy_action at the raw feed, before any ONNX preprocessing."""
    def __init__(self, actor, session):
        self.actor = actor
        self.session = session

    def run(self, outputs, feed):
        args = [torch.from_numpy(feed[k]) for k in
                ('proprio', 'root_quat_hist', 'ref_joint_pos', 'ref_root')]
        native = self.actor(*args).numpy()
        got, = self.session.run(outputs, feed)
        if native.shape != (29,) or got.shape != (29,) or not np.isfinite([native, got]).all():
            raise ValueError('Invalid action')
        self.error = np.abs(got - native)
        self.bad = ~np.isclose(got, native, atol=1e-4, rtol=1e-4)
        return [got]


def compare_row(pair, out, row):
    path = out / row['id'] / 'trace.npz'
    ref = Path(row['reference'])
    if S.sha256(path) != row['trace_sha'] or S.sha256(ref) != row['ref_sha']:
        raise ValueError(f'Changed trace or reference: {path}')
    d, _ = S.load_reference(ref)
    n = len(d['q'])
    with np.load(path) as x:
        obs, actions = x['obs_history'], x['actions']
        quats = np.c_[x['root_quat'], x['ref_root_quat']].astype('f')
    if not n or len(obs) != n or len(quats) != n or actions.shape != (n, 29):
        raise ValueError(f'Incomplete trace: {path}')
    errors = np.empty_like(actions)
    bad = np.empty(actions.shape, dtype=bool)
    for i in range(n):
        hist = quats[np.maximum(0, np.arange(i-9, i+1))]
        pred = legacy_action(pair, obs[None, i], hist, d, i)[0]
        if not np.max(abs(pred - actions[i])) < 1e-5:
            raise ValueError(f'ONNX trace mismatch: {path}:{i}')
        errors[i], bad[i] = pair.error, pair.bad
    return dict(id=row['id'], frames=n, max_abs=float(errors.max()),
                mismatches=int(bad.sum()), first_bad=np.argwhere(bad)[:1].tolist())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pt', type=Path)
    parser.add_argument('id')
    parser.add_argument('--stdout', action='store_true', help='do not modify suite directory')
    args = parser.parse_args()
    out = BASE / args.id
    doc = json.loads((out / 'summary.json').read_text())
    model = Path(doc['model'])
    if S.sha256(model) != doc['sha256'] or len(doc['rows']) != 12:
        raise ValueError('Changed model or incomplete suite')
    actor = load(args.pt)
    if (actor.H, actor.K) != (10, 10):
        raise ValueError('Expected D2 H10 K10')
    op = ort.SessionOptions()
    op.intra_op_num_threads = op.inter_op_num_threads = 1
    pair = Compare(actor, ort.InferenceSession(str(model), op, providers=['CPUExecutionProvider']))
    rows = [compare_row(pair, out, row) for row in doc['rows']]
    report = dict(pt=str(args.pt), pt_sha256=S.sha256(args.pt), onnx_sha256=doc['sha256'],
                  atol=1e-4, rtol=1e-4, frames=sum(r['frames'] for r in rows),
                  max_abs=max(r['max_abs'] for r in rows), rows=rows,
                  passed=not any(r['mismatches'] for r in rows))
    if not args.stdout:
        write(out / 'parity.json', report)
    print(json.dumps(report, allow_nan=False))
    if not report['passed']:
        raise SystemExit('Native parity failed')


if __name__ == '__main__':
    main()
