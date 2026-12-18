"""Reference contracts only; no tracker weights, physics, or deployment claims."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools import f1_ref_stream as rs
from tools import f1_unified_command as uc


class Runtime:
    """Deterministic LocoGen API double, with deliberately hostile auxiliary v."""

    def __init__(self):
        self.calls = []

    def cadence_for(self, mode, speed):
        assert mode == "walk"
        return 1.8 + speed / 2

    def step(self, phase, cadence, cmd, mode):
        self.calls.append((phase, cadence, cmd.copy(), mode))
        s = np.sin(2 * np.pi * phase)
        return dict(q=np.full(29, s if mode == "walk" else -0.5), z=0.7, roll=0.05, pitch=-0.04,
                    v=np.array([-100., 200., 30.]), contact=np.array([(1 + s) / 2, (1 - s) / 2]))


def yaw(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def zrot(ang):
    c, s = np.cos(ang), np.sin(ang)
    return np.array([[c, -s], [s, c]])


class UnifiedCommandTest(unittest.TestCase):
    def test_walk_slew_body_heading_and_network_conditioning(self):
        rt = Runtime()
        commands = [(1, [0.3, 0, 0]), (40, [0.6, 0, 0]), (80, [1., 0, 0]), (140, [1.4, 0, 0]),
                    (200, [0, 0.3, 0]), (285, [-0.4, 0, 0]), (345, [0, 0, 0.5]), (400, [0, 0, -0.5]),
                    (480, [0, 0, 0])]
        plan = uc.compile_plan(rt, {"frames": 550, "events": [{"f": f, "cmd": cmd} for f, cmd in commands]})
        p, R, trace = plan.stream.root_p, plan.stream.d["root_R"], plan.trace["frames"]
        cur, goal, heading, xy, phase, cadence = np.zeros(3), np.zeros(3), 0., np.zeros(2), 0., 0.
        for f, (net_phase, net_cad, net_cmd, mode) in enumerate(rt.calls):
            goal = np.asarray(dict(commands).get(f, goal))
            lim = np.array([1, .8, 2]) * rs.CONTROL_DT
            cur += np.clip(goal - cur, -lim, lim)
            heading += cur[2] * rs.CONTROL_DT
            xy += zrot(heading) @ cur[:2] * rs.CONTROL_DT
            expected_mode = "walk" if cur.any() else "stand"
            goal_cad = 1.8 + np.linalg.norm(cur[:2]) / 2 if expected_mode == "walk" else 0.
            cadence += np.clip(goal_cad - cadence, -.04, .04)
            np.testing.assert_allclose(net_cmd, cur, atol=1e-12)
            np.testing.assert_allclose(p[f, :2], xy, atol=5e-7)
            np.testing.assert_allclose(R[f, :2, 0] / np.linalg.norm(R[f, :2, 0]),
                                       zrot(heading)[:, 0], atol=1e-7)
            self.assertEqual(mode, expected_mode)
            self.assertAlmostEqual(net_cad, cadence)
            self.assertAlmostEqual(net_phase, phase)
            self.assertEqual(trace[f]["phase"], net_phase)
            if mode == "walk":
                phase = (phase + cadence * rs.CONTROL_DT / 2) % 1
        np.testing.assert_allclose(plan.stream.q[-1], -0.5, atol=3e-4)
        self.assertTrue(all(row["source"] == "stand" for row in trace[520:]))
        # The outgoing posture/contact is unchanged on the stand -> walk boundary.
        np.testing.assert_array_equal(plan.stream.q[1], plan.stream.q[0])
        self.assertEqual(trace[1]["contact"], trace[0]["contact"])

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.motion = {}
        for name, n, origin, heading in (("r.npz", 252, 4., -.7), ("c.npz", 1016, -8., 1.1)):
            t = np.arange(n)
            p = np.stack([origin + .035 * t, 2 + .006 * t, .8 + .015 * np.cos(t / 4)], axis=1)
            angles = heading + .0013 * t
            quat = np.stack([np.cos(angles / 2), t * 0., t * 0., np.sin(angles / 2)], axis=1)
            q = np.repeat((1.2 + .002 * t)[:, None], 29, axis=1)
            fields = dict(contact=np.stack([.2 + .1 * np.sin(t), .7 + .1 * np.cos(t)], axis=1)) if name == "r.npz" else {}
            np.savez(self.path / name, fps=50, body_pos_w=p[:, None], body_quat_w=quat[:, None], joint_pos=q, **fields)
            self.motion[name] = (p, angles, q)

    def test_all_six_paths_full_clips_anchors_blend_and_reentry(self):
        # Walk -> run -> walk -> Charleston -> run -> Charleston -> walk.
        events = [{"f": 1, "cmd": [0.6, 0, 0.5]}, {"f": 70, "mode": "run", "play": "r.npz"},
                  {"f": 72, "cmd": [4., 0, 0]}, {"f": 80, "cmd": [-0.4, 0, 0]},
                  {"f": 383, "mode": "charleston", "play": "c.npz"},
                  {"f": 1399, "mode": "run", "play": "r.npz"},
                  {"f": 1651, "mode": "charleston", "play": "c.npz", "exit": "hold"},
                  {"t": 2671 * rs.CONTROL_DT, "release": True, "label": "resume"}]
        rt = Runtime()
        plan = uc.compile_plan(rt, {"frames": 2760, "events": events}, clip_dir=self.path)
        frames, log = plan.trace["frames"], plan.trace["events"]
        p, R, q = plan.stream.root_p, plan.stream.d["root_R"], plan.stream.q
        boundaries = [70, 322, 383, 1399, 1651, 2671]
        switches = [e for e in log if e["event"] == "switch" and e["effective_f"] in boundaries]
        self.assertEqual([e["path"] for e in switches], [["walk", "run"], ["run", "walk"],
                         ["walk", "charleston"], ["charleston", "run"], ["run", "charleston"], ["charleston", "walk"]])
        self.assertEqual([e["reason"] for e in switches], ["play", "clip_complete", "play", "play", "play", "release"])
        self.assertTrue(all(e["latency_frames"] == 0 for e in switches))
        for f in boundaries:
            np.testing.assert_allclose(p[f], p[f - 1], atol=1e-7)
            np.testing.assert_allclose(R[f], R[f - 1], atol=1e-7)
            np.testing.assert_allclose(q[f], q[f - 1], atol=1e-7)
        for f, name in [(70, "r.npz"), (383, "c.npz"), (1399, "r.npz"), (1651, "c.npz")]:
            raw_p, raw_yaw, raw_q = self.motion[name]
            end = f + len(raw_p)
            self.assertEqual([row["clip_frame"] for row in frames[f:end]], list(range(len(raw_p))))
            self.assertTrue(all(row["effective_cmd"] is None and row["phase"] is None for row in frames[f:end]))
            self.assertTrue(all(row["locogen_next_phase"] == frames[f - 1]["locogen_next_phase"] for row in frames[f:end]))
            delta = yaw(R[f - 1]) - raw_yaw[0]
            np.testing.assert_allclose(p[f:end, :2], p[f - 1, :2] + (raw_p[:, :2] - raw_p[0, :2]) @ zrot(delta).T, atol=3e-6)
            np.testing.assert_allclose(np.exp(1j * yaw(R[f:end])), np.exp(1j * (raw_yaw + delta)), atol=1e-7)
            np.testing.assert_allclose(q[end - 1], raw_q[-1], atol=1e-6)
            np.testing.assert_allclose(p[end - 1, 2], raw_p[-1, 2], atol=1e-7)
        self.assertEqual(frames[70]["contact"], frames[69]["contact"])
        self.assertEqual(frames[322]["contact"], frames[321]["contact"])
        self.assertIsNone(frames[383]["contact"])
        self.assertEqual(frames[2670]["clip_state"], "hold")
        self.assertEqual(frames[2670]["clip_frame"], 1015)
        self.assertEqual(frames[322]["phase"], frames[69]["locogen_next_phase"])
        self.assertEqual(frames[322]["cadence"], frames[69]["cadence"])
        self.assertEqual(frames[322]["effective_cmd"], [0, 0, 0])
        self.assertEqual(frames[323]["effective_cmd"], [-.02, 0, 0])
        queued = next(e for e in log if e["event"] == "command_to_generator" and e["effective_f"] == 322)
        self.assertEqual((queued["requested_f"], queued["latency_frames"]), (80, 242))
        self.assertIn(dict(event="command_superseded", requested_f=72, superseded_f=80), log)
        self.assertEqual(len(rt.calls), sum(row["phase"] is not None for row in frames))
        # Blending has decayed; contact is again the raw source to numeric precision.
        np.testing.assert_allclose(frames[320]["contact"], frames[320]["contact_raw"], atol=1e-12, rtol=0)

    def test_reject_truncation_and_invalid_switches(self):
        play = dict(f=0, mode="run", play="r.npz")
        for n, events, error in (
            (251, [play], "ends before"),
            (253, [play, {"f": 251, "release": True}], "completed clip"),
            (253, [play, dict(play, f=251)], "interrupt"),
            (253, [play, {"f": 0, "cmd": [0, 0, 0]}], "duplicated"),
            (253, [dict(play, mode="walk")], "play requires"),
            (253, [dict(play, scale=2)], "invalid event"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                uc.compile_plan(Runtime(), {"frames": n, "events": events}, clip_dir=self.path)
        rt = Runtime()
        exact = uc.compile_plan(rt, {"frames": 252, "events": [play]}, clip_dir=self.path)
        self.assertEqual(len(exact.stream), 252)
        np.testing.assert_allclose(exact.stream.q, self.motion["r.npz"][2], atol=1e-7)
        self.assertEqual(rt.calls, [])

    def test_long_plan_handoff_matches_finite_reference(self):
        n = 4115  # beyond both legacy live-history limits
        plan = uc.compile_plan(Runtime(), {"frames": n, "events": [
            {"f": 1, "cmd": [0.6, 0.3, -0.5]}, {"f": 3850, "mode": "run", "play": "r.npz"}]}, clip_dir=self.path)
        self.assertEqual(plan.stream.offset, 0)
        self.assertEqual(len(plan.stream), n)
        ref, trace = self.path / "ref.npz", self.path / "trace.json"
        plan.save(ref, trace)
        trace_data = json.loads(trace.read_text())
        self.assertEqual(len(trace_data["frames"]), n)
        self.assertEqual(trace_data["schedule"], "offline_finite")
        with np.load(ref, allow_pickle=False) as d:
            self.assertEqual(d["fps"].item(), 50)
            self.assertEqual(d["joint_names"].shape, (29,))
            arrays = [d[key] for key in ("root_p", "root_quat", "q")]
        tracker_stream = rs.RefStream(K=trace_data["goal_frames"], finite=True)
        tracker_stream.append(*arrays)
        expected = rs.preprocess(*arrays)
        # Use the tracker convention R.T @ world velocity. Legacy batch
        # preprocess transposes twice in its local-velocity einsum; finite
        # RefStream.append uses the desired transform.
        for local, world in [("root_v_local", "root_v"), ("root_w_local", "root_w")]:
            expected[local] = np.einsum("bij,bi->bj", expected["root_R"], expected[world])
        for key, val in expected.items():
            if key in plan.stream.d and key not in ("root_p", "root_quat", "q"):
                np.testing.assert_allclose(plan.stream.d[key], val, atol=2e-6)
        for f in [0, 3849, 3999, 4000, 4102, n - 2, n - 1]:
            goal = rs.goal_from_arrays(*(expected[key] for key in (
                "root_p", "root_R", "root_v_local", "root_w_local", "q", "qd")), f, 10, n - 1)
            np.testing.assert_allclose(plan.stream.goal(f), goal, atol=2e-6)
            np.testing.assert_array_equal(tracker_stream.goal(f), plan.stream.goal(f))


if __name__ == "__main__":
    unittest.main()
