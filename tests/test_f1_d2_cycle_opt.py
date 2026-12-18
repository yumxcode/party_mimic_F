"""Focused full-stride diagnostic tests; no policy or remote job required."""
import importlib.util
import io
from contextlib import redirect_stderr
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import f1_d2_cycle_opt as C

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None
if HAS_NUMPY:
    import numpy as np


def geometry():
    lhs, rhs, air = (0., .09), (.09, 0.), (.06, .07)
    # Complete flights [2,4), [10,12), [19,22), [28,30); land L,R,L,R.
    return [rhs]*2 + [air]*2 + [lhs]*6 + [air]*2 + [rhs]*7 + [air]*3 + [lhs]*6 + [air]*2 + [rhs]*3


class SelectionAndCli(unittest.TestCase):
    def test_same_foot_stride_in_order(self):
        cycles = C.complete_cycles(geometry())
        self.assertEqual(cycles, [C.Cycle(4, 22, 12, 0, ((10, 12), (19, 22))),
                                  C.Cycle(12, 30, 22, 1, ((19, 22), (28, 30)))])
        self.assertEqual(cycles[0].landings, ((4, 0), (12, 1), (22, 0)))

    def test_no_partial_or_bridged_events(self):
        sole = geometry()
        self.assertEqual(C.complete_cycles(sole[:21]), [])
        self.assertEqual(C.complete_cycles(sole[2:22]), [])
        sole[6] = (.10, .11)  # A one-tick gap cannot be silently skipped.
        self.assertEqual([c.start for c in C.complete_cycles(sole)], [12])
        sole = geometry()
        sole[12] = sole[4]  # Same-foot successive landings are not a stride.
        self.assertEqual(C.complete_cycles(sole), [])

    def test_cli_rejects_overwrite_and_unbounded_budget_before_reading(self):
        with tempfile.TemporaryDirectory() as tmp:
            ref = Path(tmp) / "ref.npz"
            ref.write_bytes(b"preserve")
            args = ["--trace", "unused.npz", "--sim", "unused.json", "--reference", str(ref)]
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                C.main(args + ["--out", str(ref)])
            self.assertEqual(raised.exception.code, 2)
            self.assertEqual(ref.read_bytes(), b"preserve")
            out = Path(tmp) / "cycle.json"
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
                C.main(args + ["--out", str(out), "--budget", str(C.MAX_BUDGET+1)])
            self.assertEqual(raised.exception.code, 2)
            self.assertFalse(out.exists())


@unittest.skipUnless(HAS_NUMPY, "requires NumPy")
class NumericalObjectives(unittest.TestCase):
    def test_cubic_basis_and_bounded_boundary_join(self):
        basis = C.spline_basis(79)
        self.assertEqual(basis.shape, (79, C.COEFFICIENTS))
        self.assertTrue((basis >= 0).all())
        np.testing.assert_allclose(basis.sum(axis=1), 1.)
        # Adjacent values are not constant action blocks and the endpoints join at zero.
        delta = basis[:, 1:-1] @ np.linspace(-.15, .15, C.COEFFICIENTS-2)
        np.testing.assert_array_equal(delta[[0, -1]], [0., 0.])
        self.assertLessEqual(abs(delta).max(), .15)
        self.assertLess(abs(np.diff(delta, n=2)).max(), .02)

    def test_cem_budget_seed_and_hard_veto(self):
        def evaluate(p):
            unsafe = p[0] > .1
            # Unsafe candidates have lower total than *any* safe candidate.
            return (dict(ankle_margin_rad=np.array([[.1], [-.001 if unsafe else .1]])),
                    dict(total=-1. if unsafe else (p[0]-.08)**2))

        baseline, best, trials = C.cem(evaluate, (1,), 35, 1., 2)
        self.assertEqual(len(trials), 35)
        self.assertEqual(trials[-1]["generation"], 3)
        self.assertTrue(any(not t["admissible"] for t in trials))
        self.assertTrue(trials[best[0]]["admissible"])
        self.assertLessEqual(best[3]["total"], baseline[3]["total"])
        self.assertEqual(trials, C.cem(evaluate, (1,), 35, 1., 2)[2])
        unsafe = lambda p: (dict(ankle_margin_rad=np.array([[-.01], [.1]])), dict(total=0.))
        self.assertIsNone(C.cem(unsafe, (1,), 3, 1., 2)[1])

    def test_objective_source_alignment_and_full_state(self):
        cycle = C.complete_cycles(geometry())[0]
        s, bw = 2, 200.
        phase = C.schedule(cycle, s)
        np.testing.assert_array_equal(phase[::s], [0]*6+[-1]*2+[1]*7+[-1]*3)
        n = len(phase)
        plant = type("Plant", (), {"qa": [7], "va": [6]})()
        refq = np.tile([0., 0., 1., 1., 0., 0., 0., 0.], (cycle.actions+1, 1))
        refv = np.zeros((cycle.actions+1, 7))
        sole = np.repeat(np.array(geometry()[cycle.start:cycle.end+1]), s, axis=0)[:n+1]
        load = np.zeros((n, 2))
        for i in (0, 1):
            load[phase == i, i] = bw
        y = dict(qpos=np.repeat(refq, s, axis=0)[:n+1], qvel=np.zeros((n+1, 7)), sole_m=sole,
                 source_normal_load_n=load, source_loaded_slip_sq_m2ps2=np.zeros((n, 2)),
                 terminal_normal_load_n=np.array([bw, 0]), delta_rad=np.zeros((cycle.actions, 1)))
        y["qpos"][:, 3:7] *= -1  # Same rotation.

        # Take a separate preserved reference view before editing rollout samples.
        refsole = sole[::s].copy()
        def cost():
            return C.objective(y, plant, cycle, refq, refv, refsole, phase, s, bw, .15)

        self.assertEqual(cost()["total"], 0.)
        y["qvel"][-1] = 1.
        y["qpos"][-1, [0, 7]] += .1
        y["qpos"][-1, 3:7] = [0., 1., 0., 0.]
        y["source_loaded_slip_sq_m2ps2"][0, 0] = .2
        load[1] = 0.
        load[phase < 0, 0] = 5.
        sole[phase.tolist().index(-1), 1] = .01  # One foot is insufficient.
        y["terminal_normal_load_n"][:] = 0.
        sole[-1, 0] = .06
        c = cost()
        self.assertTrue(all(v > 0. for k, v in c["weighted"].items() if k != "correction"))
        self.assertEqual(c["total"], sum(c["weighted"].values()))


@unittest.skipUnless(HAS_NUMPY and HAS_MUJOCO, "requires NumPy and MuJoCo")
class D2Physics(unittest.TestCase):
    def test_exact_plant_and_zero_delta_full_cycle_parity(self):
        import mujoco as mj
        from f1_d2_takeoff_shoot import Plant, S

        # A short, deterministically recorded fixture (no inference); the
        # reference schedule is supplied explicitly to isolate parity from
        # clip availability while the entire D2 plant/physics stays real.
        plant = Plant()
        m = plant.m
        d = mj.MjData(m)
        d.qpos[2] = .80
        d.ctrl[plant.ca] = d.qpos[plant.qa]
        n = len(geometry())
        x = {k: [] for k in ("qpos", "qvel", "time", "target")}
        for f in range(n):
            mj.mj_forward(m, d)
            x["qpos"].append(d.qpos.copy())
            x["qvel"].append(d.qvel.copy())
            x["time"].append(d.time)
            x["target"].append(d.ctrl[plant.ca].copy())
            if f+1 < n:
                for _ in range(S.SUBSTEPS):
                    plant.step(d)
        x = {k: np.asarray(v) for k, v in x.items()}
        c = C.complete_cycles(geometry())[0]
        state, _ = plant.recover(x, c.start)
        frozen = x["target"][c.start:c.end]
        for scale in (0., .025):
            delta = C.spline_basis(c.actions)[:, 1:-1] @ np.full((C.COEFFICIENTS-2, len(plant.delta_idx)), scale)
            expected = plant.roll(state, frozen, delta)
            observed = C.roll_cycle(plant, state, frozen, delta, S.SUBSTEPS)
            for k in ("qpos", "qvel", "time_s", "target_rad", "source_ground_contacts", "source_normal_load_n"):
                np.testing.assert_array_equal(observed[k], expected[k])
            self.assertEqual(len(observed["time_s"]), c.actions*S.SUBSTEPS+1)
            self.assertTrue((observed["source_loaded_slip_sq_m2ps2"] >= 0.).all())

        ref = dict(root_v=x["qvel"][:, :3], root_w_local=x["qvel"][:, 3:6], qd=x["qvel"][:, plant.va])
        with patch.object(Plant, "reference", return_value=(x["qpos"], np.array(geometry()))):
            row = C.optimize(x, ref, budget=3, pin=c.start)["cycles"][0]
            np.testing.assert_allclose(row["parity"]["zero_delta_max_abs_qpos_qvel"], 0., atol=1e-9)
            self.assertEqual(len(row["trials"]), 3)
            self.assertEqual(row["baseline"]["trial"], 0)
            self.assertLess(row["baseline"]["cost"]["tracking"], 1e-12)
            if row["optimized"] is not None:
                self.assertTrue(row["optimized"]["admissible"])
            damaged = dict(x, qpos=x["qpos"].copy())
            damaged["qpos"][c.end, 0] += .001
            with self.assertRaisesRegex(ValueError, "zero-delta replay diverged"):
                C.optimize(damaged, ref, budget=1, pin=c.start)


if __name__ == "__main__":
    unittest.main()
