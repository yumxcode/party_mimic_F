"""Unit tests of tools/f1_ankle_diamond.py (synthetic region; CPU MuJoCo for the tendon constraint).

    .venv311/bin/python tools/test_f1_ankle_diamond.py -v

The region file is a TEST placeholder (work/diamond_audit/ankle_region_TEST_ONLY.json), not the F1 spec.
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import f1_ankle_diamond as D
import check_motion_f1 as C

REPO = Path(__file__).resolve().parent.parent
SPEC_TEST = REPO / "work/diamond_audit/ankle_region_TEST_ONLY.json"
MJCF = REPO / "assets/f1/f1_party.xml"
OLD_REF = REPO / "deliver/deploy_kit/f1_charleston_10k/reference/charleston.npz"


class Geometry(unittest.TestCase):
    def test_diamond_margin_and_projection(self):
        r = D.AnkleRegion.from_spec_entry("left", {"type": "diamond", "center": [0, 0], "half": [0.3, 0.3]})
        self.assertAlmostEqual(float(r.margin(np.array([[0.0, 0.0]]))[0]), 0.3 / np.sqrt(2), places=9)
        self.assertAlmostEqual(float(r.margin(np.array([[0.3, 0.0]]))[0]), 0.0, places=12)
        self.assertAlmostEqual(float(r.margin(np.array([[0.4, 0.4]]))[0]), -0.5 / np.sqrt(2), places=12)
        p, d = r.project(np.array([[0.5, 0.5], [0.5, 0.0], [0.4, 0.05], [0.1, 0.1]]))
        np.testing.assert_allclose(p, [[0.15, 0.15], [0.3, 0.0], [0.3, 0.0], [0.1, 0.1]], atol=1e-9)
        self.assertAlmostEqual(float(d[0]), np.sqrt(2) * 0.35, places=9)
        self.assertAlmostEqual(float(d[2]), np.sqrt(0.01 + 0.0025), places=9)
        self.assertEqual(float(d[3]), 0.0)
        p, _ = r.project(np.array([[0.5, 0.25]]), mode="radial")
        np.testing.assert_allclose(p, [[0.2, 0.1]], atol=1e-9)  # radial keeps the pitch / roll ratio
        p, _ = r.project(np.array([[0.5, 0.25]]), mode="euclid")
        np.testing.assert_allclose(p, [[0.275, 0.025]], atol=1e-9)

    def test_shifted_diamond_and_square(self):
        r = D.AnkleRegion.from_spec_entry("left", {"type": "diamond", "center": [0.1, -0.05], "half": [0.3, 0.2]})
        m0 = float(r.margin(np.array([[0.1, -0.05]]))[0])
        self.assertGreater(m0, 0.1)
        self.assertLess(float(r.margin(np.array([[0.1 + 0.3, -0.05]]))[0]), 1e-12)  # vertex
        # a diamond larger than the square: the square (joint ranges) still applies
        big = D.AnkleRegion.from_spec_entry("left", {"type": "diamond", "center": [0, 0], "half": [0.6, 0.6]})
        sq = (-0.523599, 0.523599, -0.523599, 0.523599)
        p, d = big.project(np.array([[0.6, 0.1], [0.5, 0.5]]), square=sq)
        # (0.6, 0.1): square clip -> (0.5236, 0.1), then the shortest way onto the diamond edge p + r = 0.6 (the foot
        # (0.5118, 0.0882) lies on the segment, so it beats the vertex (0.5236, 0.0764)); distance from the ORIGINAL point
        np.testing.assert_allclose(p, [[0.5118005, 0.0882005], [0.3, 0.3]], atol=1e-6)
        self.assertAlmostEqual(float(d[0]), np.hypot(0.6 - 0.5118005, 0.1 - 0.0882005), places=4)
        self.assertAlmostEqual(float(d[1]), np.hypot(0.2, 0.2), places=9)
        self.assertEqual(len(big.vertices(sq)), 8)

    def test_polygon(self):
        # a centrally symmetric hexagon (three opposite edge pairs -> three tendons)
        r = D.AnkleRegion.from_spec_entry("right", {"type": "polygon",
                                                    "vertices": [[0.4, 0], [0.2, 0.3], [-0.2, 0.3], [-0.4, 0], [-0.2, -0.3], [0.2, -0.3]]})
        self.assertGreater(float(r.margin(np.array([[0.0, 0.0]]))[0]), 0.2)
        self.assertLess(float(r.margin(np.array([[0.0, 0.31]]))[0]), 0.0)
        self.assertLess(float(r.margin(np.array([[-0.5, 0.0]]))[0]), 0.0)
        p, d = r.project(np.array([[0.0, 0.5], [-0.6, 0.0]]))
        np.testing.assert_allclose(p, [[0.0, 0.3], [-0.4, 0.0]], atol=1e-9)
        np.testing.assert_allclose(d, [0.2, 0.2], atol=1e-9)
        t = r.tendons()
        self.assertEqual(len(t), 3)  # three opposite pairs (hexagon)
        self.assertTrue(all(abs(ti["range"][0]) < 900 for ti in t))  # no one-sided fallback needed
        # the asymmetric hexagon of the TEST spec has only one opposite pair -> one-sided tendons for the rest
        spec = D.AnkleRegionSpec.load(SPEC_TEST)
        self.assertEqual(len(spec.regions["right"].tendons()), 5)
        self.assertEqual(sum(abs(ti["range"][0]) > 900 for ti in spec.regions["right"].tendons()), 4)


class Spec(unittest.TestCase):
    def test_load_summary_and_tendons(self):
        spec = D.AnkleRegionSpec.load(SPEC_TEST)
        self.assertEqual(spec.safety_margin, 0.02)
        self.assertIn("TEST_ONLY", spec.name)
        t = spec.regions["left"].tendons()
        self.assertEqual(len(t), 2)
        a, b = 0.45, 0.35
        nrm = np.sqrt(1 / a**2 + 1 / b**2)
        for ten in t:
            self.assertAlmostEqual(abs(ten["coef"][0]), (1 / a) / nrm, places=12)
            self.assertAlmostEqual(abs(ten["coef"][1]), (1 / b) / nrm, places=12)
            self.assertAlmostEqual(ten["range"][0], -1 / nrm, places=12)
            self.assertAlmostEqual(ten["range"][1], 1 / nrm, places=12)
        self.assertNotEqual(np.sign(t[0]["coef"][1]), np.sign(t[1]["coef"][1]))  # p/a + r/b and p/a - r/b
        # the tendon names / coefficients are stable for the same region (deterministic MJCF)
        self.assertEqual(t, spec.regions["left"].tendons())
        with self.assertRaises(ValueError):
            D.AnkleRegionSpec.load(REPO / "assets/f1/f1_urdf_limits.json")

    def test_gate_on_old_reference_fails_then_passes_after_projection(self):
        spec = D.AnkleRegionSpec.load(SPEC_TEST)
        res = D.check_npz(spec, OLD_REF)
        self.assertFalse(res["pass"])  # the square-retargeted reference lives in the square's corners
        self.assertGreater(res["sides"]["left"]["violations"], 100)
        self.assertGreater(res["sides"]["left"]["max_abs_l1"], 0.9)
        with np.load(OLD_REF) as d:
            names = d["joint_names"].astype(str).tolist()
            q = np.array(d["joint_pos"], float)
        sq = (-0.523599, 0.523599, -0.523599, 0.523599)
        moved = {}
        for s in D.SIDES:
            ip, ir = D.ankle_columns(names, s)
            # the retargeter targets the region shrunk by the safety margin (what the gate then checks)
            p, dd = spec.regions[s].shrunk(spec.safety_margin).project(q[:, [ip, ir]], square=sq, mode="euclid")
            q[:, [ip, ir]] = p
            moved[s] = float(dd.max())
        res2 = D.check_npz(spec, OLD_REF)  # unchanged file still fails
        self.assertFalse(res2["pass"])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "proj.npz"
            with np.load(OLD_REF) as d:
                arrs = {k: d[k] for k in d.files if k != "joint_pos"}
                np.savez(out, **arrs, joint_pos=q)
            res3 = D.check_npz(spec, out)
        self.assertTrue(res3["pass"])
        self.assertEqual(res3["sides"]["left"]["below_margin"], 0)
        self.assertGreater(moved["left"], 0.2)


class MuJoCo(unittest.TestCase):
    def _model(self, with_region: bool):
        import mujoco
        import f1_sim2sim as S
        tables = S.f1_tables()
        names = list(tables["F1_JOINT_NAMES"])
        g = [S.gains(tables, n) for n in names]
        kp, kd, eff, arm = [x[0] for x in g], [x[1] for x in g], [x[2] for x in g], [x[3] for x in g]
        import xml.etree.ElementTree as ET
        import tempfile
        tree = ET.parse(MJCF)
        for geom in tree.getroot().iter("geom"):
            if int(geom.get("contype", "1")) or int(geom.get("conaffinity", "1")):
                geom.set("contype", "0")
                geom.set("conaffinity", "1")
        spec = D.AnkleRegionSpec.load(SPEC_TEST) if with_region else None
        D.add_to_model_build(tree.getroot(), spec)
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, dir=str(MJCF.parent)) as tmp:
            tree.write(tmp.name)
            path = tmp.name
        try:
            model = S.build_model(Path(path), names, kp, kd, eff, arm)
        finally:
            Path(path).unlink()
        S.apply_mujoco_cfg(model)
        return model, names, spec, mujoco

    def test_tendons_compiled_and_constraint_holds(self):
        model, names, spec, mujoco = self._model(True)
        self.assertEqual(model.ntendon, 7)  # left diamond: 2 tendons; right asymmetric hexagon: 1 pair + 4 one-sided
        ten_names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, i) for i in range(model.ntendon)]
        self.assertIn("left_ankle_region_t0", ten_names)
        self.assertIn("left_ankle_region_t1", ten_names)
        for s in D.SIDES:
            for ten in spec.regions[s].tendons():
                tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, ten["name"])
                self.assertGreaterEqual(tid, 0)
                np.testing.assert_allclose(model.tendon_range[tid], ten["range"], atol=1e-9)
                self.assertEqual(int(model.tendon_limited[tid]), 1)
        # physics: no gravity, PD targets at the square corner of both ankles for 1 s; the tendon limit must hold
        # (penetration of the stiff limit: ~0.014 rad at the extreme push, 0.004 rad at a moderate target)
        model.opt.gravity[:] = 0.0
        data = mujoco.MjData(model)
        qa = np.array([model.jnt_qposadr[model.joint(n).id] for n in names])
        va = np.array([model.jnt_dofadr[model.joint(n).id] for n in names])
        ca = np.array([model.actuator(f"motor_{n}").id for n in names])
        import re
        q0 = np.zeros(len(names))
        for k, v in S_default_joint_pos().items():
            for i, n in enumerate(names):
                if re.fullmatch(k, n):
                    q0[i] = v
        data.qpos[0:3] = [0, 0, 0.586]
        data.qpos[3:7] = [1, 0, 0, 0]
        data.qpos[qa] = q0
        target = q0.copy()
        for i, n in enumerate(names):
            if "ankle" in n:
                target[i] = 0.5236  # the far square corner: pitch 0.5236, roll 0.5236
        data.ctrl[ca] = target
        mujoco.mj_forward(model, data)
        hist = []
        n_steps = int(1.0 / (0.02 / S_DECIMATION()))
        for _ in range(n_steps):
            mujoco.mj_step(model, data)
            hist.append([float(spec.regions[s].margin(np.array([[data.qpos[qa[D.ankle_columns(names, s)[0]]],
                                                               data.qpos[qa[D.ankle_columns(names, s)[1]]]]]))[0])
                         for s in D.SIDES])
        hist = np.array(hist)
        self.assertLess(-hist[:, :2].min(), 0.03, f"transient penetration at the impact {-hist.min():.4f} rad")
        self.assertLess(-hist[-60:].min(), 0.005, f"steady-state penetration {-hist[-60:].min():.4f} rad")
        self.assertLess(-hist[-1].min(), 0.005)
        # without the region the same command reaches the square corner
        model0, names0, _, mj0 = self._model(False)
        self.assertEqual(model0.ntendon, 0)
        model0.opt.gravity[:] = 0.0
        d0 = mj0.MjData(model0)
        qa0 = np.array([model0.jnt_qposadr[model0.joint(n).id] for n in names0])
        ca0 = np.array([model0.actuator(f"motor_{n}").id for n in names0])
        d0.qpos[0:3] = [0, 0, 0.586]
        d0.qpos[3:7] = [1, 0, 0, 0]
        d0.qpos[qa0] = q0
        d0.ctrl[ca0] = target
        for _ in range(int(1.0 / (0.02 / S_DECIMATION()))):
            mj0.mj_step(model0, d0)
        ip, ir = D.ankle_columns(names0, "left")
        l1 = abs(d0.qpos[qa0[ip]]) + abs(d0.qpos[qa0[ir]])
        self.assertGreater(l1, 0.9)  # square corner reached (|p| + |r| ~ 1.047)

    def test_mjspec_and_xml_paths_agree(self):
        import mujoco
        spec = D.AnkleRegionSpec.load(SPEC_TEST)
        ms = mujoco.MjSpec.from_file(str(MJCF))
        D.add_to_mjspec(ms, spec)
        m1 = ms.compile()
        with tempfile.TemporaryDirectory(dir=str(MJCF.parent)) as tmp:
            out = Path(tmp) / "diamond.xml"
            D.write_mjcf(spec, MJCF, out)
            m2 = mujoco.MjModel.from_xml_path(str(out))
        self.assertEqual(m1.ntendon, m2.ntendon)
        np.testing.assert_allclose(m1.tendon_range, m2.tendon_range)
        np.testing.assert_allclose(m1.wrap_prm[: m1.nwrap], m2.wrap_prm[: m2.nwrap])
        np.testing.assert_allclose(m1.tendon_invweight0, m2.tendon_invweight0)
        # every other model constant is unchanged by the tendon block
        for attr in ("jnt_range", "dof_armature", "body_mass", "geom_friction", "actuator_forcerange"):
            np.testing.assert_allclose(getattr(m1, attr), getattr(m2, attr))
        np.testing.assert_allclose(m1.tendon_solref_lim, m2.tendon_solref_lim)
        np.testing.assert_allclose(m1.tendon_solimp_lim, m2.tendon_solimp_lim)
        np.testing.assert_allclose(m1.tendon_solref_lim[0], [0.01, 1.0])
        base = mujoco.MjModel.from_xml_path(str(MJCF))
        np.testing.assert_allclose(base.jnt_range, m1.jnt_range)
        self.assertEqual(base.ntendon, 0)


def S_default_joint_pos():
    import f1_sim2sim as S
    return S._default_joint_pos_dict()


def S_DECIMATION():
    import f1_sim2sim as S
    return S.DECIMATION


if __name__ == "__main__":
    unittest.main()
