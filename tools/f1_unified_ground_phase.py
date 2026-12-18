#!/usr/bin/env python3
"""Offline feature probe for the experimental H10 ground-anchored phase.

Read one JSON object from stdin: {"goal": [730 numbers], "ref_root_z": number}.
The scalar is the current reference root's world z in metres (flat ground z=0).
No policy, simulator, measured state, or auxiliary reference labels are loaded.
"""
import argparse
import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
import struct
import sys
from xml.etree import ElementTree


VERSION = "sole_ground_z_v1"
K, ROW, DT = 10, 73, .02
XML = Path(__file__).resolve().parents[1] / "work/d2/pm/assets/f1/f1_party.xml"
XML_SHA = "23f7b527febc1dace8c11472d7908546330b6ebd4774353a25e67ce8329df4b8"
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
AXIS = (1, 0, 2, 1, 1, 0)


@lru_cache(maxsize=1)
def geometry():
    xml = XML.read_bytes()
    if hashlib.sha256(xml).hexdigest() != XML_SHA:
        raise ValueError("ground phase requires the pinned D2 F1 MJCF")
    root = ElementTree.fromstring(xml).find("./worldbody/body[@name='base_link']")

    def pos(e):
        return tuple(map(float, e.get("pos", "0 0 0").split()))

    legs = []
    for side in ("left", "right"):
        body, offsets = root, []
        for joint in LEG:
            body = body.find(f"body[@name='{side}_{joint}']")
            offsets.append(pos(body))
        spheres = [body.find(f"geom[@name='{side}_ankle_roll_sphere{i}']") for i in range(4)]
        legs.append((tuple(offsets), tuple((pos(g), float(g.get("size"))) for g in spheres)))
    return tuple(legs)


def f32(x, label):
    if type(x) not in (float, int):
        raise ValueError(f"{label} must contain only finite float32 numbers")
    try:
        x, = struct.unpack("<f", struct.pack("<f", x))
        if math.isfinite(x):
            return x
    except (OverflowError, struct.error):
        pass
    raise ValueError(f"{label} must contain only finite float32 numbers")


def relative_soles(row, legs):
    # The yaw-only reference basis preserves world up. Reconstruct the z row
    # from the row-major first two rotation columns and their cross product.
    up0 = (row[7], row[8], row[3] * row[6] - row[4] * row[5])

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))

    for foot, (offsets, spheres) in enumerate(legs):
        up, z = list(up0), row[2]
        for axis, offset, q in zip(AXIS, offsets, row[15 + 6 * foot : 21 + 6 * foot]):
            z += dot(up, offset)
            # up @ positive hinge rotation about axis; update its cyclic pair.
            i, j = (axis + 1) % 3, (axis + 2) % 3
            c, s = math.cos(q), math.sin(q)
            up[i], up[j] = c * up[i] + s * up[j], c * up[j] - s * up[i]
        yield z + min(dot(up, corner) - radius for corner, radius in spheres)


def ground_phase(goal, ref_root_z):
    """Return absolute [K,2] sole heights and [K,3] left/right/flight features."""
    if not isinstance(goal, (list, tuple)) or len(goal) != K * ROW:
        raise ValueError("goal must be a flat 730-vector")
    root_z = f32(ref_root_z, "ref_root_z")
    g = [f32(x, "goal") for x in goal]
    legs = geometry()
    relative = [tuple(relative_soles(g[i:i + ROW], legs)) for i in range(0, len(g), ROW)]
    height = [tuple(z + root_z for z in row) for row in relative]
    # Constant root_z cancels in horizon differences. Repeat the last interval
    # at the tail, as in sole_window_v1. Only the clearance origin changes.
    speed = [tuple(abs(b - a) / DT for a, b in zip(x, y)) for x, y in zip(relative, relative[1:])]

    def sigmoid(x):
        e = math.exp(-abs(x))
        return 1 / (1 + e) if x >= 0 else e / (1 + e)

    phase = []
    for (zl, zr), (vl, vr) in zip(height, speed + speed[-1:]):
        left = sigmoid((.025 - zl) / .010) * sigmoid((.25 - vl) / .10)
        right = sigmoid((.025 - zr) / .010) * sigmoid((.25 - vr) / .10)
        phase.append((left, right, (1 - left) * (1 - right)))
    return height, phase


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        record = json.load(sys.stdin)
        if not isinstance(record, dict) or set(record) != {"goal", "ref_root_z"}:
            raise ValueError("expected exactly goal and ref_root_z")
        height, phase = ground_phase(record["goal"], record["ref_root_z"])
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(version=VERSION, sole_z=height, phase=phase), allow_nan=False))


if __name__ == "__main__":
    main()
