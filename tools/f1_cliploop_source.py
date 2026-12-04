#!/usr/bin/env python3
"""ClipLoopSource: the non-parametric fallback locomotion source (motion-matching style, no network).

At each command change it picks, among the gated library clips of the current gait category (walk / run), the
clip whose mean velocity vector (vx, vy, wz in the pelvis heading frame) is closest to the command, then plays
it **time-scaled** by cmd speed / clip speed (clamped to [0.7, 1.3]) and looped (re-anchored at the loop point,
inertialised by the ReferenceManager). Standing (|cmd| small) holds the current frame. Feet are real mocap
contacts, so the stance feet do not slide by construction; the cost is a discrete style per speed band.

Same interface as LocoGenSource: filter (CommandFilter), step() -> (p, quat, q, info), reset_pose().
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from f1_cmd_stream import CommandFilter, rot_z, rpy_to_R, wrap
from f1_ref_stream import load_motion_npz, mat_to_quat, quat_to_mat

DT = 0.02


def clip_mean_velocity(root_p, root_quat, win=50):
    R = np.array([quat_to_mat(q) for q in root_quat])
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    v = np.gradient(root_p, axis=0) / DT
    c, s = np.cos(yaw), np.sin(yaw)
    vx, vy = c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]
    wz = np.gradient(np.unwrap(yaw)) / DT
    # 1 s moving average, then the mean over the clip's middle 80 %
    sm = lambda x: np.convolve(x, np.ones(win) / win, mode="same")  # noqa: E731
    n = len(vx)
    a, b = int(0.1 * n), max(int(0.9 * n), int(0.1 * n) + 1)
    return np.array([sm(vx)[a:b].mean(), sm(vy)[a:b].mean(), sm(wz)[a:b].mean()])


class ClipLoopSource:
    def __init__(self, libraries: dict[str, str], index_cache: str | None = None, scale_range=(0.7, 1.3)):
        """libraries: {category: dir} e.g. {"walk": "data/motions/f1_walk,f1_walk_cmd", "run": "..."}"""
        self.filter = CommandFilter()
        self.scale_range = scale_range
        self.index = self._load_index(libraries, index_cache)
        self.clip = None  # (p, quat, q) arrays
        self.i = 0.0
        self.scale = 1.0
        self.name = None
        self.pos = np.array([0.0, 0.0, 0.6])
        self.psi = 0.0
        self.last = None
        self.key = None  # (mode, clip name) currently playing
        self.switches = 0
        self.jump = False  # set when the pose may be discontinuous (clip switch / loop); the manager inertialises it
        self.Rz0, self.dxy, self.dz, self.dpsi = np.eye(3), np.zeros(2), 0.0, 0.0

    @staticmethod
    def _load_index(libraries, cache):
        if cache and Path(cache).exists():
            return json.loads(Path(cache).read_text())
        idx = {}
        for cat, dirs in libraries.items():
            for d in dirs.split(","):
                for p in sorted(Path(d).glob("*.npz")):
                    rp, rq, q, _ = load_motion_npz(str(p))
                    if len(q) < 100:
                        continue
                    idx[f"{cat}:{p.stem}"] = {"dir": d, "name": p.stem, "cat": cat, "frames": int(len(q)),
                                               "vel": clip_mean_velocity(rp, rq).round(4).tolist()}
        if cache:
            Path(cache).parent.mkdir(parents=True, exist_ok=True)
            Path(cache).write_text(json.dumps(idx, indent=0))
        return idx

    def _select(self, cmd, mode):
        """nearest clip in command space: forward / backward / lateral / turning clips are distinguished by
        their own mean velocity vector; only clips of the gait category are candidates."""
        cands = [(k, v) for k, v in self.index.items() if v["cat"] == mode]
        cmd = np.asarray(cmd)
        speed = np.hypot(cmd[0], cmd[1])
        if speed < 0.15:  # turning in place: match wz only (clips that barely translate)
            cands = [(k, v) for k, v in cands if np.hypot(v["vel"][0], v["vel"][1]) < 0.25]
            key = min(cands, key=lambda kv: abs(kv[1]["vel"][2] - cmd[2]))[0] if cands else None
        else:
            key = min(cands, key=lambda kv: np.sum((np.array(kv[1]["vel"][:2]) - cmd[:2]) ** 2) + 0.3 * (np.array(kv[1]["vel"][2]) - cmd[2]) ** 2)[0]
        return key

    def _load(self, key):
        v = self.index[key]
        rp, rq, q, _ = load_motion_npz(f"{v['dir']}/{v['name']}.npz")
        return rp, rq, q

    def reset_pose(self, p, quat, phase=None, q_ref=None):
        self.pos = np.array(p, np.float64)
        R = quat_to_mat(quat)
        self.psi = np.arctan2(R[1, 0], R[0, 0])
        self.clip = None
        self.key = None

    def _anchor(self, i0):
        """place clip frame i0 at the current reference root: yaw + xy offset (height offset kept for continuity)."""
        R_c = quat_to_mat(self.clip[1][i0])
        self.dpsi = wrap(self.psi - np.arctan2(R_c[1, 0], R_c[0, 0]))
        self.Rz0 = rot_z(self.dpsi)
        self.dxy = self.pos[:2] - (self.Rz0 @ self.clip[0][i0])[:2]
        self.dz = self.pos[2] - self.clip[0][i0][2]

    def step(self):
        cmd, mode = self.filter.step()
        if mode == "stand":
            # hold the current frame (static reference); the previous clip is dropped
            p, quat, q = self.last[:3] if self.last is not None else (self.pos.copy(), mat_to_quat(rpy_to_R(0, 0, self.psi)), np.zeros(29))
            self.clip, self.key = None, None
            self.last = (p, quat, q, {"mode": "stand", "cmd": cmd, "cmd_target": self.filter.target.copy(), "v": np.zeros(3), "phase": 0.0, "cadence": 0.0,
                                      "contact": np.zeros(2), "clip": None, "scale": 0.0})
            return self.last
        key = self._select(cmd, mode)
        if key != self.key or self.clip is None:
            self.clip = self._load(key)
            self.key = key
            self.i = 0.0
            self.switches += 1
            self.jump = True  # pose discontinuity at the clip switch
            self._anchor(int(self.i))
        rp, rq, q = self.clip
        n = len(q)
        vel = np.array(self.index[key]["vel"])
        speed = float(np.hypot(cmd[0], cmd[1]))
        if np.hypot(vel[0], vel[1]) > 0.1:
            self.scale = float(np.clip(speed / np.hypot(vel[0], vel[1]), *self.scale_range))
        elif abs(cmd[2]) > 0.1:
            self.scale = float(np.clip(abs(cmd[2]) / max(abs(vel[2]), 0.1), *self.scale_range))
        i0 = int(np.floor(self.i))
        if i0 >= n - 1:  # loop: restart from frame 0, re-anchored to the current root
            self.i = 0.0
            i0 = 0
            self.jump = True
            self._anchor(0)
        i1 = min(i0 + 1, n - 1)
        a = self.i - np.floor(self.i)
        pj = q[i0] * (1 - a) + q[i1] * a
        p_c = rp[i0] * (1 - a) + rp[i1] * a
        q0, q1 = rq[i0], rq[i1].copy()
        if np.dot(q0, q1) < 0:
            q1 = -q1
        quat_c = q0 * (1 - a) + q1 * a
        quat_c /= np.linalg.norm(quat_c)
        p_w = self.Rz0 @ p_c
        p_w[:2] += self.dxy
        p_w[2] += self.dz
        R_w = self.Rz0 @ quat_to_mat(quat_c)
        self.psi = np.arctan2(R_w[1, 0], R_w[0, 0])
        self.pos = p_w.copy()
        self.i += self.scale
        self.last = (p_w, mat_to_quat(R_w), pj, {"mode": mode, "cmd": cmd, "cmd_target": self.filter.target.copy(), "v": vel * self.scale,
                                                 "phase": (self.i / n) % 1.0, "cadence": 0.0, "contact": np.zeros(2), "clip": self.index[key]["name"], "scale": self.scale})
        return self.last
