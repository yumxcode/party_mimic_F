#!/usr/bin/env python3
"""50 Hz reference motion stream for the PartyMimic F1 tracker: the one interface between an upper-layer
motion source (motion file, mocap clip player, conditional generator) and the frozen tracking policy.

A stream frame is  root position (3) + root quaternion (wxyz, 4) + 29 joint positions in F1_JOINT_NAMES order,
exactly what MotionLib (pm_src/src/partymimic/motion.py) reads from a motion file. Velocities are the same
central finite differences MotionLib uses (one-sided at the ends), and ``goal`` is MotionLib.goal for the
joint interface: for the K = 10 future frames f+1..f+K (clamped to the end of a finite stream),
per frame  [dp 3, rot 6D 6, root_v_local 3, root_w_local 3, q 29, qd * 0.1 29]  = 73, concatenated -> 730.
The goal depends on the reference only (no FK), so any source that produces those three arrays per frame can
drive the tracker through the external-goal ONNX (tools/f1_export_stream_onnx.py).

``RefStream`` keeps the whole stream (finite clip) or a sliding history (live generator, ``maxlen``): the
goal of frame f needs frames up to f+K+1 (central velocity of frame f+K), ``ready(f)`` tells.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CONTROL_DT = 0.02
GOAL_FRAME = 3 + 6 + 3 + 3 + 2 * 29  # 73
GOAL_Q_OFFSET = 15


# ---------------------------------------------------------------- rotations (PartyMimic rotations.py, numpy)


def quat_to_mat(q):
    q = np.asarray(q, np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0], R[..., 0, 1], R[..., 0, 2] = 1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)
    R[..., 1, 0], R[..., 1, 1], R[..., 1, 2] = 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)
    R[..., 2, 0], R[..., 2, 1], R[..., 2, 2] = 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(m):
    """PartyMimic rotations.mat_to_quat (wxyz, w >= 0)."""
    qw = np.sqrt(max(1 + m[0, 0] + m[1, 1] + m[2, 2], 1e-10)) / 2
    qx = np.sqrt(max(1 + m[0, 0] - m[1, 1] - m[2, 2], 1e-10)) / 2
    qy = np.sqrt(max(1 - m[0, 0] + m[1, 1] - m[2, 2], 1e-10)) / 2
    qz = np.sqrt(max(1 - m[0, 0] - m[1, 1] + m[2, 2], 1e-10)) / 2
    cands = np.array([
        [qw, (m[2, 1] - m[1, 2]) / (4 * qw), (m[0, 2] - m[2, 0]) / (4 * qw), (m[1, 0] - m[0, 1]) / (4 * qw)],
        [(m[2, 1] - m[1, 2]) / (4 * qx), qx, (m[0, 1] + m[1, 0]) / (4 * qx), (m[0, 2] + m[2, 0]) / (4 * qx)],
        [(m[0, 2] - m[2, 0]) / (4 * qy), (m[0, 1] + m[1, 0]) / (4 * qy), qy, (m[1, 2] + m[2, 1]) / (4 * qy)],
        [(m[1, 0] - m[0, 1]) / (4 * qz), (m[0, 2] + m[2, 0]) / (4 * qz), (m[1, 2] + m[2, 1]) / (4 * qz), qz],
    ])
    q = cands[np.argmax(np.abs(cands).max(axis=1))]
    return q / np.linalg.norm(q)


def quat_to_rotvec(q):
    q = q if q[0] >= 0 else -q
    v = q[1:]
    s = np.linalg.norm(v)
    if s < 1e-9:
        return 2 * v
    return v / s * (2 * np.arctan2(s, q[0]))


def so3_log(R):
    return quat_to_rotvec(mat_to_quat(R))


def yaw_mat(R):
    """PartyMimic rotations.yaw_mat: heading from the projected x axis (same 1e-9 regulariser)."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = np.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = np.zeros_like(c), np.ones_like(c)
    return np.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def mat_to_6d(R):
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


def quat_slerp(q0, q1, t):
    """PartyMimic rotations.quat_slerp (t in [0, 1] on the last axis of q0/q1: (..., 4) and (...,))."""
    q0 = np.asarray(q0, np.float64)
    q1 = np.asarray(q1, np.float64).copy()
    flip = np.sum(q0 * q1, axis=-1) < 0
    q1[flip] *= -1
    d = np.clip(np.sum(q0 * q1, axis=-1), -1, 1)
    th = np.arccos(d)
    s = np.sin(th)
    small = s < 1e-6
    t = np.asarray(t, np.float64)[:, None] if np.ndim(t) == 1 else np.asarray(t, np.float64)
    out = np.where(small[:, None], q0, (np.sin((1 - t) * th[:, None]) * q0 + np.sin(t * th[:, None]) * q1) / np.maximum(s, 1e-6)[:, None])
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def gradient(x, dt):
    """MotionLib._gradient: central differences, one-sided at the ends (float32 arithmetic like the torch original)."""
    x = np.asarray(x, np.float32)
    g = np.zeros_like(x)
    if len(x) < 2:
        return g
    g[1:-1] = (x[2:] - x[:-2]) / np.float32(2 * dt)
    g[0] = (x[1] - x[0]) / np.float32(dt)
    g[-1] = (x[-1] - x[-2]) / np.float32(dt)
    return g


# ---------------------------------------------------------------- preprocessing (MotionLib.__init__)


def resample_to_50hz(root_p, root_quat, q, src_fps):
    """MotionLib resampling: n = floor((T-1)/fps / CONTROL_DT) + 1 frames at 50 Hz (linear, slerp)."""
    T = root_p.shape[0]
    dur = (T - 1) / src_fps
    n = int(np.floor(dur / CONTROL_DT)) + 1
    t = np.arange(n, dtype=np.float32) * np.float32(CONTROL_DT * src_fps)
    i0 = np.clip(np.floor(t).astype(int), 0, T - 2)
    a = np.clip(t - i0, 0, 1).astype(np.float32)[:, None]
    p = root_p[i0].astype(np.float32) * (1 - a) + root_p[i0 + 1].astype(np.float32) * a
    j = q[i0].astype(np.float32) * (1 - a) + q[i0 + 1].astype(np.float32) * a
    quat = quat_slerp(root_quat[i0], root_quat[i0 + 1], np.clip(t - i0, 0, 1)).astype(np.float32)
    return p, quat, j


def preprocess(root_p, root_quat, q):
    """Per-frame derived quantities of MotionLib: root_R, root_v, root_w (world), qd, root_v_local, root_w_local.
    Velocities are finite differences, so they depend on the neighbours: for a live stream recompute on the
    appended window (``RefStream.push``)."""
    R = quat_to_mat(root_quat)
    v = gradient(root_p, CONTROL_DT)
    qd = gradient(q, CONTROL_DT)
    w = np.zeros_like(v, dtype=np.float32)
    if len(root_p) >= 2:
        w[1:-1] = np.array([so3_log(R[i + 1] @ R[i - 1].T) for i in range(1, len(root_p) - 1)], np.float32) / np.float32(2 * CONTROL_DT)
        w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
        w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
    Rt = R.transpose(0, 2, 1)
    v_local = np.einsum("bji,bj->bi", Rt, v)
    w_local = np.einsum("bji,bj->bi", Rt, w)
    return {"root_p": root_p.astype(np.float32), "root_quat": root_quat.astype(np.float32), "root_R": R, "q": q.astype(np.float32),
            "root_v": v, "root_w": w, "qd": qd, "root_v_local": v_local.astype(np.float32), "root_w_local": w_local.astype(np.float32)}


def load_motion_npz(path):
    """PartyMimic motion file (load_npz): body_pos_w[:, 0], body_quat_w[:, 0], joint_pos, fps -> 50 Hz stream arrays.
    Always through MotionLib's resampling, even at 50 Hz: its frame count is floor((T-1)/fps/0.02) + 1, which can
    be one less than T (Male2_B9: 251 of 252), and the baked ONNX was exported with it."""
    d = np.load(path)
    fps = float(np.asarray(d["fps"]).reshape(-1)[0])
    p, quat, j = d["body_pos_w"][:, 0].astype(np.float64), d["body_quat_w"][:, 0].astype(np.float64), d["joint_pos"].astype(np.float64)
    names = [str(n) for n in d["joint_names"]] if "joint_names" in d.files else None
    p, quat, j = resample_to_50hz(p, quat, j, fps)
    return p.astype(np.float32), quat.astype(np.float32), j.astype(np.float32), names


def goal_from_arrays(root_p, root_R, root_v_local, root_w_local, q, qd, f, K, last):
    """MotionLib.goal (joint interface) for one current frame f with future frames clamped to ``last``."""
    fut = np.minimum(f + np.arange(1, K + 1), last)
    H = yaw_mat(root_R[f])
    Ht = H.T
    dp = (root_p[fut] - root_p[f][None]) @ Ht.T  # H^T (p_fut - p_f)
    rot = mat_to_6d(Ht[None] @ root_R[fut])
    feats = np.concatenate((dp, rot, root_v_local[fut], root_w_local[fut], q[fut], qd[fut] * np.float32(0.1)), -1)
    return feats.reshape(-1).astype(np.float32)


class RefStream:
    """Reference frames at 50 Hz with MotionLib's derived velocities and goal features.

    finite=True: a clip, the goal clamps future frames to the last one (baked-ONNX semantics).
    finite=False: a live stream; the source must have appended frames up to f+K+1 before ``goal(f)``.
    """

    def __init__(self, K: int = 10, finite: bool = True, maxlen: int = 2000):
        self.K, self.finite, self.maxlen = K, finite, maxlen
        self.root_p = np.zeros((0, 3), np.float32)
        self.root_quat = np.zeros((0, 4), np.float32)
        self.q = np.zeros((0, 29), np.float32)
        self.d = preprocess(self.root_p, self.root_quat, self.q)
        self.offset = 0  # global index of self.root_p[0] (sliding history)

    @classmethod
    def from_motion_file(cls, path, K: int = 10):
        s = cls(K=K, finite=True)
        p, quat, j, names = load_motion_npz(path)
        s.append(p, quat, j)
        s.names = names
        return s

    def __len__(self):
        return self.offset + len(self.root_p)

    def append(self, root_p, root_quat, q):
        root_p = np.asarray(root_p, np.float32).reshape(-1, 3)
        root_quat = np.asarray(root_quat, np.float32).reshape(-1, 4)
        q = np.asarray(q, np.float32).reshape(-1, 29)
        m = len(root_p)
        self.root_p = np.concatenate((self.root_p, root_p))
        self.root_quat = np.concatenate((self.root_quat, root_quat))
        self.q = np.concatenate((self.q, q))
        # canonical w >= 0 (the baked ONNX stores mat_to_quat(R), w >= 0; R itself is sign invariant)
        flip = self.root_quat[len(self.root_quat) - m:, 0] < 0
        self.root_quat[len(self.root_quat) - m:][flip] *= -1
        self._trim()
        self._update(len(self.root_p) - m - 2)  # the frame before the first new one changes from one-sided to central

    push = append

    def _update(self, start):
        """Derived quantities of rows start.. (finite differences: a new frame changes the velocity of the frame
        before it), incremental so a live push costs O(1)."""
        N = len(self.root_p)
        start = max(start, 0)
        d = self.d
        for key in ("root_R", "root_v", "root_w", "qd", "root_v_local", "root_w_local"):
            d[key] = np.concatenate((d[key][:start], np.zeros((N - start,) + d[key].shape[1:], d[key].dtype)))
        for i in range(start, N):
            d["root_R"][i] = quat_to_mat(self.root_quat[i])
        dt = np.float32(CONTROL_DT)
        for i in range(start, N):
            if 0 < i < N - 1:
                d["root_v"][i] = (self.root_p[i + 1] - self.root_p[i - 1]) / (2 * dt)
                d["qd"][i] = (self.q[i + 1] - self.q[i - 1]) / (2 * dt)
                d["root_w"][i] = so3_log(d["root_R"][i + 1] @ d["root_R"][i - 1].T) / (2 * dt)
            elif i == 0 and N > 1:
                d["root_v"][i] = (self.root_p[1] - self.root_p[0]) / dt
                d["qd"][i] = (self.q[1] - self.q[0]) / dt
                d["root_w"][i] = so3_log(d["root_R"][1] @ d["root_R"][0].T) / dt
            elif i == N - 1 and N > 1:
                d["root_v"][i] = (self.root_p[i] - self.root_p[i - 1]) / dt
                d["qd"][i] = (self.q[i] - self.q[i - 1]) / dt
                d["root_w"][i] = so3_log(d["root_R"][i] @ d["root_R"][i - 1].T) / dt
            d["root_v_local"][i] = d["root_R"][i].T @ d["root_v"][i]
            d["root_w_local"][i] = d["root_R"][i].T @ d["root_w"][i]

    def _trim(self):
        """Live stream: keep the last ``maxlen`` frames (the goal needs f-1 .. f+K+1, the policy history needs only
        the robot state; sources that need a longer history keep their own)."""
        if self.finite or len(self.root_p) <= self.maxlen:
            return
        cut = len(self.root_p) - self.maxlen
        self.root_p, self.root_quat, self.q = self.root_p[cut:], self.root_quat[cut:], self.q[cut:]
        self.offset += cut

    def last(self):
        return len(self) - 1

    def ready(self, f):
        """Frame f's goal is final once frame f+K+1 exists (central velocity of f+K); finite streams clamp instead."""
        return self.finite or len(self) > f + self.K + 1

    def goal(self, f, K=None):
        K = K or self.K
        i = f - self.offset
        assert 0 <= i < len(self.root_p), (f, self.offset, len(self.root_p))
        return goal_from_arrays(self.root_p, self.d["root_R"], self.d["root_v_local"], self.d["root_w_local"], self.q, self.d["qd"],
                                i, K, len(self.root_p) - 1 if self.finite else min(i + K, len(self.root_p) - 1))

    def frame(self, f):
        i = f - self.offset
        return self.root_p[i], self.root_quat[i], self.q[i]

    def next_anchor_quat(self, f):
        i = min(f - self.offset + 1, len(self.root_p) - 1)
        return self.root_quat[i]


def goal_dim(K: int = 10) -> int:
    return K * GOAL_FRAME


if __name__ == "__main__":
    import sys

    s = RefStream.from_motion_file(sys.argv[1] if len(sys.argv) > 1 else "data/motions/f1_walk/B3_walk1_weichai_f1_29.npz")
    print(len(s), s.goal(0).shape, s.goal(0)[:6])
