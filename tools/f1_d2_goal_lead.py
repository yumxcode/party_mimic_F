#!/usr/bin/env python3
"""Diagnostic goal-window advance only; never changes the replay/scoring clock."""
import argparse
import json
from pathlib import Path

import numpy as np
import f1_unified_run as R


class LeadGoal:
    def __init__(self, actor, reference, lead):
        self.actor, self.reference, self.lead = actor, reference, lead
        self.tick = 0

    def __call__(self, history, goal):
        f = self.tick
        self.tick += 1
        if self.lead:
            look = min(f + self.lead, len(self.reference['q']) - 1)
            goal[:] = R.S.goal_at(self.reference, look)[None]
        return self.actor(history, goal)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('reference', 'onnx', 'out'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--lead', type=int, choices=(0, 1, 2, 4), required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    ref, info = R.S.load_reference(a.reference)
    sess = R.P.session(a.onnx)
    report = dict(info, fell_at=None, fell_at_s=None, stage='setup',
                  diagnostic_only=True, goal_advance_ticks=a.lead, project_ankle_target=False,
                  sha256={k: R.S.sha256(v) for k, v in dict(reference=a.reference, onnx=a.onnx, xml=R.S.XML).items()})
    rows, subs = [], []
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        R.replay(ref, LeadGoal(R.P.onnx_policy(sess), ref, a.lead), rows, subs, report,
                 history_length=R.P.history_length(sess))
    R.outputs(a.out/'trace.npz', rows, subs, report)
    report['success'] = report['complete'] and report['fell_at'] is None
    with (a.out/'sim.json').open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
    return int(not report['complete'])


if __name__ == '__main__':
    raise SystemExit(main())
