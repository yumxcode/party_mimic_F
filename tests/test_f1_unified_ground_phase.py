"""Local tests of the ground-anchor feature contract (no training dependencies)."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import f1_unified_ground_phase as G


def flat_goal():
    rows = [[0.] * 73 for _ in range(10)]
    for row in rows:
        row[3] = row[6] = 1.
    return rows


def flatten(rows):
    return [x for row in rows for x in row]


def mv(R, p):
    return [sum(a * b for a, b in zip(row, p)) for row in R]


def mm(A, B):
    return list(zip(*(mv(A, col) for col in zip(*B))))


def rotate(a, q):
    # Full Rodrigues rotation, independent of the tool's projected-up update.
    x, y, z = a
    cross = ((0, -z, y), (z, 0, -x), (-y, x, 0))
    c, s = math.cos(q), math.sin(q)
    return [[c * (i == j) + s * cross[i][j] + (1 - c) * a[i] * a[j]
             for j in range(3)] for i in range(3)]


def world_soles(p, R, q):
    def translate(p, R, e):
        offset = map(float, e.get("pos", "0 0 0").split())
        return [a + b for a, b in zip(p, mv(R, tuple(offset)))]

    root = ElementTree.parse(G.XML).find("./worldbody/body[@name='base_link']")
    result = []
    for i, side in enumerate(("left", "right")):
        point, rot, body = p, R, root
        for k in range(6):
            body = next(b for b in body.findall("body") if b.get("name").startswith(side + "_"))
            point = translate(point, rot, body)
            axis = tuple(map(float, body.find("joint").get("axis", "0 0 1").split()))
            rot = mm(rot, rotate(axis, q[i * 6 + k]))
        result.append(min(translate(point, rot, geom)[2] - float(geom.get("size"))
                          for geom in body.findall("geom") if "sphere" in geom.get("name", "")))
    return result


class GroundPhaseTest(unittest.TestCase):
    def test_nonzero_world_fk_all_horizon_rows(self):
        root_z = .625
        heading = rotate((0, 0, 1), .8)
        rows = flat_goal()
        expected = []
        for k, row in enumerate(rows):
            relative_R = mm(rotate((1, 0, 0), .15 + k * .02), rotate((0, 1, 0), -.22))
            row[3:9] = [a for r in relative_R for a in r[:2]]
            row[:3] = [.04 * k, -.05, (k - 4) / 128]
            row[15:27] = [(i - 4) / 32 + (-1)**i * k / 128 for i in range(12)]
            p = mv(heading, row[:3])
            p[2] += root_z
            expected.append(world_soles(p, mm(heading, relative_R), row[15:27]))
        actual, _ = G.ground_phase(flatten(rows), root_z)
        for want, got in zip(expected, actual):
            for x, y in zip(want, got):
                self.assertAlmostEqual(x, y, delta=2e-7)

    def test_same_730_vector_distinguishes_ground_and_air(self):
        goal = flatten(flat_goal())
        near_z, near = G.ground_phase(goal, .6)
        high_z, high = G.ground_phase(goal, .72)
        for (left, right), (lhigh, rhigh), h, hh in zip(near_z, high_z, near, high):
            self.assertAlmostEqual(left, .6 - (.10005 + .13595 + .33 + .0336583 + .002), places=7)
            self.assertAlmostEqual(left, right)
            self.assertAlmostEqual(lhigh - left, .12, places=7)
            self.assertAlmostEqual(rhigh - right, .12, places=7)
            self.assertGreater(min(h[:2]), .8)
            self.assertLess(h[2], .03)
            self.assertGreater(hh[2], .99)

    def test_speed_and_tail_preserve_original_convention(self):
        rows = flat_goal()
        rows[-1][2] = 1 / 64
        z, phase = G.ground_phase(flatten(rows), .6)
        sig = lambda x: 1 / (1 + math.exp(-x))
        for k in (0, 8, 9):
            speed = (1 / 64) / .02 if k >= 8 else 0.
            support = sig((.025 - z[k][0]) / .010) * sig((.25 - speed) / .10)
            self.assertAlmostEqual(phase[k][0], support)
            self.assertAlmostEqual(phase[k][1], support)
            self.assertAlmostEqual(phase[k][2], (1 - support)**2)
        self.assertEqual(z[0], z[8])
        self.assertGreater(phase[0][0], phase[8][0])

    def test_standalone_scalar_validation(self):
        goal = flatten(flat_goal())
        for bad in (None, True, ".6", [.6], float("nan"), float("inf"), 1e100, 10**400):
            with self.subTest(value=bad), self.assertRaisesRegex(ValueError, "ref_root_z"):
                G.ground_phase(goal, bad)
        for bad in (goal[:-1], goal + [.6], flat_goal(), goal[:-1] + [float("nan")]):
            with self.assertRaisesRegex(ValueError, "goal"):
                G.ground_phase(bad, .6)

    def test_cli_requires_root_z_on_every_record(self):
        goal = flatten(flat_goal())
        command = [sys.executable, G.__file__]
        result = subprocess.run(command, input=json.dumps(dict(goal=goal, ref_root_z=.6)),
                                capture_output=True, text=True, check=True)
        record = json.loads(result.stdout)
        self.assertEqual(record["version"], G.VERSION)
        self.assertEqual(len(record["sole_z"]), 10)
        self.assertEqual(len(record["phase"]), 10)
        for bad in (dict(goal=goal), dict(goal=goal, ref_root_z=.6, measured_z=.5)):
            result = subprocess.run(command, input=json.dumps(bad), capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("expected exactly goal and ref_root_z", result.stderr)
            self.assertFalse(result.stdout)
