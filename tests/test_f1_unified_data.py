"""Quick tests: python -m unittest discover -s tests -p test_f1_unified_data.py."""
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f1_unified_data as u

NAMES = list(json.loads((REPO / "assets/f1/f1_urdf_limits.json").read_text()))


def raw_clip(path, fps=60):
    path.parent.mkdir(parents=True, exist_ok=True)
    q = np.zeros((160, 36))
    q[:, 2:4] = [.6, 1]
    np.savez(path, qpos=q, fps=fps, robot_joint_names=NAMES, source_sequence_key="run2_subject1")


def high_clip(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = 160
    np.savez(path, fps=50, joint_pos=np.zeros((t, 29)), joint_vel=np.zeros((t, 29)), joint_names=NAMES,
             root_pos_w=np.tile([0., 0., .6], (t, 1)), root_quat_w=np.tile([1., 0., 0., 0.], (t, 1)),
             root_lin_vel_w=np.zeros((t, 3)), root_ang_vel_w=np.zeros((t, 3)))


class UnifiedData(unittest.TestCase):
    def test_aliases_reserve_subject_across_packs(self):
        self.assertEqual(u.source_aliases("running_v2__019_jog_arc__lafan1_walk3_subject2_7128-7314"), {"lafan1:subject2"})
        self.assertEqual(u.source_aliases("LAFAN_slow_walk1_s2_weichai_f1_29"), {"lafan1:subject2"})
        self.assertEqual(u.source_aliases("stage2_in__ACCAD_Male2Ru_C11_-_run_turn_left_90"), {"accad:male2"})
        self.assertEqual(u.source_aliases("accad_running__M2_C3_run"), {"accad:male2"})
        self.assertEqual(u.source_aliases("slow_cmu__137_28_stageii__000__1374-1595"), {"cmu:subject137"})
        self.assertEqual(u.source_aliases("rehazenter__2014005_C1_01"), {"rehazenter:subject2014005"})
        self.assertIn("cmu:legacy-accm-c4", u.source_aliases("CMU_run_accM_C4_weichai_f1_29"))

    def test_transitive_reservation_and_unknown_quarantine(self):
        rows = [dict(aliases=a, sha256=h, pin_status=p) for a, h, p in [
            (["lafan1:subject2", "reviewed:x"], "aa", "verified"),
            (["reviewed:x"], "bb", "verified"), ([], "bb", "verified"),
            ([], "cc", "unverified_export"), (["reviewed:y"], "dd", "not_at_pin")]]
        u.assign_groups(rows, u.OFFICIAL_GROUPS)
        self.assertEqual([r["split"] for r in rows], ["reserved"] * 3 + ["quarantine"] * 2)
        self.assertEqual(len({r["source_group"] for r in rows[:3]}), 1)
        self.assertEqual(rows[2]["reserved_by"], ["lafan1:subject2"])

    def test_first_whole_then_nonoverlap(self):
        def evaluate(a, b):
            return {"interval": [a, b], "pass": (a, b) != (0, 450)}
        all_reports, selected = u.select_windows(450, evaluate)
        self.assertEqual([r["interval"] for r in selected], [[0, 200], [200, 400]])
        self.assertIn([300, 450], [r["interval"] for r in all_reports])
        self.assertEqual(len(u.select_windows(85, lambda a, b: {"pass": True})[0]), 1)

    def test_coupling_is_not_rectangular(self):
        q = np.zeros((3, 29))
        q[:, NAMES.index("left_ankle_pitch_joint")] = [0., .48, -.5]
        q[:, NAMES.index("left_ankle_roll_joint")] = [0., .15, .15]
        d, ref, hard = u.diamond_margins(q, NAMES)
        np.testing.assert_allclose(d[:, 0], [0., .582, -.398])
        self.assertLess(ref[1, 0], 0.)
        self.assertGreater(hard[1, 0], 0.)
        self.assertLess(hard[2, 1], 0.)

    def test_inventory_both_formats_and_manifest(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            root, out = tmp / "umr_data", tmp / "new"
            r1 = "F1/accad_running/C7_run_backwards.npz"
            r2 = "F1_high/slowly_walk_v0/npz/rehazenter__2014005_C1_01.npz"
            r3 = "F1_high/run_plus_v0.2/npz/running_v2__022_lafan1_run1_subject2_1-120.npz"
            raw_clip(root / r1)
            high_clip(root / r2)
            raw_clip(root / r3)
            (root / r2).parents[1].joinpath("index.csv").write_text("npz,source\nnpz/rehazenter__2014005_C1_01.npz,Rehazenter\n")
            self.assertEqual(u.main(["--umr-root", str(tmp), "--out", str(out), "--inventory-only"]), 0)
            report = json.loads((out / "inventory.json").read_text())
            self.assertEqual(report["latest"], u.LATEST)
            self.assertFalse(report["upstream"]["missing_families"])
            rows = {r["path"]: r for r in report["sources"]}
            self.assertEqual(rows[r1]["release_delta"], "unchanged")
            self.assertEqual(rows[r1]["split"], "reserved")
            self.assertEqual(rows[r2]["release_delta"], "added")
            self.assertEqual(rows[r2]["category"], "walk")
            self.assertEqual(rows[r2]["pack_index_row"]["source"], "Rehazenter")
            self.assertEqual(rows[r2]["pin_status"], "unverified_export")
            self.assertIn("source_sequence_key", rows[r2]["metadata_unavailable"])
            self.assertEqual(rows[r3]["split"], "reserved")
            self.assertEqual(rows[r3]["category"], "run")
            self.assertEqual(u.decode_motion(root / r1)[4], 60)
            self.assertEqual(u.decode_motion(root / r2)[4], 50)
            self.assertFalse((out / "train").exists())
            with self.assertRaisesRegex(ValueError, "output must"):
                u.validate_output(root, out)

    def test_exact_targets_are_distinct_and_decodable(self):
        for rel, expected in u.TARGETS.values():
            src = REPO / rel
            if not src.is_file():
                self.skipTest("private D2 references not staged")
            self.assertEqual(u.sha256(src), expected)
            self.assertEqual(u.decode_motion(src)[4], 50)
        self.assertNotEqual(u.TARGETS["ref6"][1], u.TARGETS["m16"][1])

    @unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("mujoco", "scipy")), "physics dependencies unavailable")
    def test_real_recipe_and_gate_reports(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            out = folder / "out"
            out.mkdir()
            rel = "F1_high/slowly_walk_v0/npz/rehazenter__2014005_C1_01.npz"
            high_clip(folder / rel)
            rows, _ = u.inventory(folder, {})
            u.assign_groups(rows, u.OFFICIAL_GROUPS)
            builder = u.Builder(out)
            builder.prepare(folder, rows[0], True)
            audit = out / "audit" / rows[0]["id"]
            self.assertTrue((audit / "native.gates.json").exists())
            with np.load(audit / "roll10.frames.npz") as frames:
                self.assertEqual(frames["diamond_reference_margin_rad"].shape, (160, 4))
                self.assertEqual(frames["joint_velocity_margin_rad_s"].shape, (159, 29))
            rep = json.loads((audit / "roll10.gates.json").read_text())["windows"][0]
            self.assertIn("ankle_diamond", rep)
            self.assertIn("legacy_nine_gate_pass", rep)


if __name__ == "__main__":
    unittest.main()
