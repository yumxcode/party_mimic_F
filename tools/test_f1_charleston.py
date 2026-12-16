import tempfile
import unittest
from pathlib import Path

import numpy as np
import f1_charleston as C


class Synthetic(unittest.TestCase):
    def setUp(self):
        n = C.N
        self.x = dict(f=np.arange(n), time=np.arange(n)/50, reset=np.zeros(n), z=np.ones(n),
                      tilt=np.zeros(n), local=np.zeros(n), adduct=np.zeros(n), xy_delta=np.zeros((n, 2)),
                      left=np.zeros((n, 4, 3)), right=np.zeros((n, 4, 3)), joint_delta=np.zeros((n, 29)),
                      train=np.zeros((n, 29)), deploy=np.zeros((n, 29)))

    def score(self, **kw):
        return C.score(dict(self.x, **kw), .2038, .076)

    def test_endpoints(self):
        self.assertTrue(self.score()['pass'])
        self.assertEqual(self.score()['end_s'], 20.3)
        self.x['z'][0] = .25
        self.assertEqual(self.score()['fell_at'], 0)
        self.x['z'][0] = 1
        self.x['tilt'][-1] = .8
        self.assertEqual(self.score()['first_event_s'], 20.3)

    def test_integrity(self):
        for key in ('train', 'deploy', 'f', 'z'):
            with self.assertRaises(ValueError):
                self.score(**{key: self.x[key][:-1]})
        for key, value in [('f', 2), ('time', 0), ('reset', 1), ('train', np.nan), ('left', np.inf)]:
            a = self.x[key].copy()
            a[3] = value
            with self.assertRaises(ValueError):
                self.score(**{key: a})

    def test_elementwise(self):
        self.x['train'][0, 0] = 100
        self.x['deploy'][0, 0] = 100.01
        self.assertTrue(self.score()['pass'])
        self.x['deploy'][-1, -1] = .000101
        r = self.score()
        self.assertFalse(r['pass'])
        self.assertEqual(r['first_frame_joint'], [1015, 28])

    def test_stance(self):
        self.x['left'][::8, :, 2] = .1
        self.x['right'][:, :, 0] = np.arange(C.N)[:, None]*.02
        r = self.score()
        self.assertFalse(r['checks']['A4'])
        self.assertAlmostEqual(r['feet']['right']['slip_m'], 20.3)

    def test_inference_errors(self):
        feed = {k: np.zeros(8) for k in C.KEYS}
        def fail(_):
            raise RuntimeError('synthetic')
        def ok(_):
            return np.zeros(29)
        for bad in (fail, lambda _: np.full(29, np.inf), lambda _: np.zeros((1, 29))):
            for pair in [(ok, bad), (bad, ok)]:
                with self.assertRaises((RuntimeError, ValueError)):
                    C.infer(feed.copy(), *pair)

    def test_failure_report(self):
        import json
        from unittest.mock import patch
        def fail(args, rows):
            rows.append(dict(f=0, deploy=np.zeros(29)))
            raise RuntimeError('train failed')
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            out = Path(tmp)/'run'
            argv = ['eval', '--out', str(out), '--training', __file__, '--onnx', __file__, '--motion', __file__]
            with patch('sys.argv', argv), patch.object(C, 'rollout', fail), patch('builtins.print'):
                self.assertEqual(C.main(), 1)
            result = json.loads((out/'result.json').read_text())
            self.assertFalse(result['pass'])
            self.assertIn('train failed', result['error'])
            with np.load(out/'trace.npz') as trace:
                self.assertEqual(trace['f'].tolist(), [0])

    def test_real_runtimes_synthetic_graph(self):
        import torch
        class Toy(torch.nn.Module):
            def forward(self, p, h, q, r):
                return p[:29] + h[0] + q[:29] + r[0]
        inputs = tuple(torch.arange(n, dtype=torch.float32)+i for i, n in enumerate([93, 8, 87, 21]))
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            onnx, ts = Path(tmp)/'toy.onnx', Path(tmp)/'toy.pt'
            torch.jit.trace(Toy(), inputs).save(str(ts))
            torch.onnx.export(Toy(), inputs, str(onnx), input_names=list(C.KEYS), output_names=['action'],
                              opset_version=17, dynamo=False)
            h, k, dep, train = C.policies(onnx, ts)
            self.assertEqual((h, k), (1, 1))
            row = dict(zip(C.KEYS, (v.numpy() for v in inputs)))
            C.infer(row, dep, train)
            np.testing.assert_array_equal(row['train'], row['deploy'])


if __name__ == '__main__':
    unittest.main()
