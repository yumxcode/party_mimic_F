"""Quick tests: python -m unittest discover -s tests -p test_f1_unified_data.py."""
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import pickle
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import f1_unified_data as u

NAMES = list(json.loads((REPO / "assets/f1/f1_urdf_limits.json").read_text()))


def raw_clip(path, fps=60, names=NAMES):
    path.parent.mkdir(parents=True, exist_ok=True)
    q = np.zeros((160, 36))
    q[:, 2:4] = [.6, 1]
    np.savez(path, qpos=q, fps=fps, robot_joint_names=names, source_sequence_key="run2_subject1")


def high_clip(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = 160
    np.savez(path, fps=50, joint_pos=np.zeros((t, 29)), joint_vel=np.zeros((t, 29)), joint_names=NAMES,
             root_pos_w=np.tile([0., 0., .6], (t, 1)), root_quat_w=np.tile([1., 0., 0., 0.], (t, 1)),
             root_lin_vel_w=np.zeros((t, 3)), root_ang_vel_w=np.zeros((t, 3)))


def historical_member(names=NAMES, shape=(29,)):
    # NumPy 1.x protocol-3 ndarray prefix/suffix. Keep this fixture independent
    # of the installed writer (NumPy 2.x writes a different pickle format).
    header = repr(dict(descr="|O", fortran_order=False, shape=shape)).encode("ascii")
    header = header.ljust(117) + b"\n"
    prefix = (
        b"\x80\x03cnumpy.core.multiarray\n_reconstruct\nq\x00cnumpy\nndarray\nq\x01"
        b"K\x00\x85q\x02C\x01bq\x03\x87q\x04Rq\x05(K\x01K\x1d\x85q\x06cnumpy\ndtype\nq\x07"
        b"X\x02\x00\x00\x00O8q\x08\x89\x88\x87q\x09Rq\x0a(K\x03X\x01\x00\x00\x00|q\x0b"
        b"NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x3ftq\x0cb\x89]q\x0d("
    )
    strings = b"".join(b"X" + struct.pack("<I", len(name)) + name + bytes((ord("q"), i))
                       for i, name in enumerate(map(str.encode, names), 14))
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(header)) + header + prefix + strings + b"etq+b."


def replace_name_member(path, member):
    key = "robot_joint_names.npy"
    with ZipFile(path) as archive:
        others = {k: archive.read(k) for k in archive.namelist() if k != key}
    with ZipFile(path, "w") as archive:
        for k, value in others.items():
            archive.writestr(k, value)
        archive.writestr(key, member)


class LegacyNameGrammar(unittest.TestCase):
    def test_historical_member_and_order_without_unpickling(self):
        names = NAMES[::-1]
        with patch.object(pickle, "load", side_effect=AssertionError("must not unpickle")), \
                patch.object(pickle, "loads", side_effect=AssertionError("must not unpickle")):
            self.assertEqual(u._legacy_robot_joint_names(BytesIO(historical_member(names))), names)

    def test_fallback_reads_only_the_exact_npz_member(self):
        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("robot_joint_names.npy", historical_member())
            archive.writestr("other.npy", b"not an NPY file")
        with ZipFile(data) as archive:
            npz = MagicMock(zip=archive)
            npz.__getitem__.side_effect = ValueError("object arrays disabled")
            self.assertEqual(u._raw_robot_joint_names(npz), NAMES)
            npz.__getitem__.assert_called_once_with("robot_joint_names")

    def test_malformed_and_unknown_encodings(self):
        valid = historical_member()
        first_name = NAMES[0].encode()
        slot = b"X" + struct.pack("<I", len(first_name)) + first_name
        for label, member in {
            "foreign reduction": valid.replace(slot, b"cbuiltins\nstr\n)R", 1),
            "unknown opcode": valid.replace(slot, b"\xff", 1),
            "invalid utf8": valid.replace(first_name, b"\xff" + first_name[1:], 1),
            "unknown protocol": valid.replace(b"\x80\x03", b"\x80\x04", 1),
            "unknown header version": valid[:6] + b"\x02" + valid[7:],
            "wrong descriptor": valid.replace(b"'|O'", b"'|i'", 1),
            "wrong header shape": historical_member(shape=(1, 29)),
            "wrong payload shape": valid.replace(b"K\x01K\x1d", b"K\x01K\x1c", 1),
            "wrong list length": historical_member(NAMES[:-1]),
            "truncated": valid[:-1],
            "trailing bytes": valid + b".",
            "oversize": valid + bytes(4096),
        }.items():
            with self.subTest(label=label), self.assertRaisesRegex(ValueError, "unsupported legacy"):
                u._legacy_robot_joint_names(BytesIO(member))


class SourceGrouping(unittest.TestCase):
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


class UnifiedData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np
        try:
            import numpy as np
        except ModuleNotFoundError as exc:
            if exc.name != "numpy":
                raise
            raise unittest.SkipTest("NumPy is unavailable") from exc

    def test_np_savez_object_names(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            names = NAMES[::-1]
            raw_clip(path, names=np.array(names, dtype=object))
            with ZipFile(path) as archive:
                member = archive.read("robot_joint_names.npy")
            end = 10 + int.from_bytes(member[8:10], "little")
            with patch.object(pickle, "load", side_effect=AssertionError("must not unpickle")), \
                    patch.object(pickle, "loads", side_effect=AssertionError("must not unpickle")):
                if member[end:end + 2] != b"\x80\x03":
                    with self.assertRaisesRegex(ValueError, "unsupported legacy"):
                        u.decode_motion(path)
                    replace_name_member(path, historical_member(names))
                _, _, joints, decoded_names, fps = u.decode_motion(path)
            self.assertEqual(decoded_names, names)
            self.assertEqual(joints.shape, (160, 29))
            self.assertEqual(fps, 60)

    def test_decode_rejects_foreign_reduction_and_non_f1_names(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw.npz"
            raw_clip(path)
            foreign = historical_member().replace(b"cnumpy\nndarray\n", b"cbuiltins\nstr\n", 1)
            replace_name_member(path, foreign)
            with self.assertRaisesRegex(ValueError, "unsupported legacy"):
                u.decode_motion(path)
            replace_name_member(path, historical_member(NAMES[:-1] + ["not_an_f1_joint"]))
            with self.assertRaisesRegex(ValueError, "invalid motion dimensions, F1 joint names"):
                u.decode_motion(path)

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
            replace_name_member(root / r1, historical_member())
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
            self.assertEqual(u.decode_motion(root / r3)[4], 60)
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
