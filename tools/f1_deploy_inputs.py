#!/usr/bin/env python3
"""Inputs of the deploy ONNX (PartyMimic tools/export_deploy_onnx.py) for a robot runtime — pure numpy, no simulator.

This is the reference implementation of the four graph inputs; tools/f1_deploy_check.py drives the MuJoCo replay
with the same class, so what is validated here is what the robot should do.

Graph inputs per control step (float32, unbatched 1-D; H = history steps, K = goal frames, J = joints):
  proprio        [H*93]     per step, oldest first: q - q0 (J), qd (J), root angular velocity in the root frame (3),
                            projected gravity -R[2, :] (3), previous action (J)        -> R: robot attitude, motion frame
  root_quat_hist [H*8]      per step: robot root quat wxyz in the motion frame (4), reference root quat wxyz at that
                            step's frame (4); the graph forms 6D(R_robot^T R_ref) per step
  ref_joint_pos  [(K+2)*J]  reference joint pos at frames f..f+K+1 (clamped to the clip's last frame)
  ref_root       [(K+2)*7]  reference root pos xyz + quat wxyz at frames f..f+K+1
Output: action [J]; joint target = q0 + action_scale * action under the training PD gains at 50 Hz.

Per step on the robot:
    inputs = dep.inputs()                       # dict of the four arrays
    action = session.run(["action"], inputs)[0]
    command = q0 + action_scale * action        # PD target, hold for 20 ms
    dep.act(action)                             # a_prev = action, frame += 1
    ... after the step, read the sensors ...
    dep.observe(q, qd, w_b, quat_wxyz)          # the observation of the new frame (gyro w_b in the root frame;
                                                #   quat_wxyz = attitude estimate in the motion frame)
Reset (as partymimic.evaluate): dep.reset(q, qd, w_b, quat_wxyz) fills both histories with the first step, a_prev = 0,
frame 0; the motion frame is defined here: the robot should stand on the reference's first pose (rel = identity).
"""
from __future__ import annotations

import numpy as np


def quat_to_mat(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class DeployInputs:
    def __init__(self, motion_npz, q0, history: int = 10, goal_frames: int = 10):
        d = np.load(motion_npz)
        fps = float(np.asarray(d["fps"]).reshape(-1)[0])
        assert abs(fps - 50.0) < 1e-9, f"reference must be 50 Hz (got {fps}); resample it first"
        self.jq = np.asarray(d["joint_pos"], float)                      # (T, J)
        self.rp = np.asarray(d["body_pos_w"][:, 0], float)              # (T, 3) root position, motion frame
        self.rq = np.asarray(d["body_quat_w"][:, 0], float)            # (T, 4) root quat wxyz
        self.rq = self.rq / np.linalg.norm(self.rq, axis=1, keepdims=True)
        self.T = len(self.jq)
        self.q0 = np.asarray(q0, float)
        self.J = len(self.q0)
        self.H, self.K = int(history), int(goal_frames)
        self.P = 3 * self.J + 6
        self.obs_hist = np.zeros((self.H, self.P), np.float32)
        self.quat_hist = np.zeros((self.H, 8), np.float32)
        self.a_prev = np.zeros(self.J)
        self.f = 0

    # ---- observation of the current frame ----
    def _step(self, q, qd, w_b, quat_wxyz):
        quat_wxyz = np.asarray(quat_wxyz, float)
        quat_wxyz = quat_wxyz / np.linalg.norm(quat_wxyz)
        g_b = -quat_to_mat(quat_wxyz)[2, :]
        proprio = np.concatenate((np.asarray(q, float) - self.q0, np.asarray(qd, float), np.asarray(w_b, float), g_b, self.a_prev))
        return proprio.astype(np.float32), np.concatenate((quat_wxyz, self.rq[self.f])).astype(np.float32)

    def reset(self, q, qd, w_b, quat_wxyz):
        """Both histories = the first observation repeated, a_prev = 0, frame 0 (partymimic.evaluate)."""
        self.a_prev = np.zeros(self.J)
        self.f = 0
        proprio, quats = self._step(q, qd, w_b, quat_wxyz)
        self.obs_hist[:] = proprio[None]
        self.quat_hist[:] = quats[None]

    def observe(self, q, qd, w_b, quat_wxyz):
        """Append the observation of the current frame f (oldest step dropped)."""
        proprio, quats = self._step(q, qd, w_b, quat_wxyz)
        self.obs_hist = np.concatenate((self.obs_hist[1:], proprio[None]), 0)
        self.quat_hist = np.concatenate((self.quat_hist[1:], quats[None]), 0)

    def act(self, action):
        """After the PD step: the action becomes a_prev and the reference advances one frame."""
        self.a_prev = np.asarray(action, float)
        self.f += 1

    # ---- graph inputs of the current frame ----
    def inputs(self) -> dict:
        idx = np.minimum(np.arange(self.f, self.f + self.K + 2), self.T - 1)  # clamped like sim2real's slicing
        return {
            "proprio": self.obs_hist.reshape(-1),
            "root_quat_hist": self.quat_hist.reshape(-1),
            "ref_joint_pos": self.jq[idx].reshape(-1).astype(np.float32),
            "ref_root": np.concatenate((self.rp[idx], self.rq[idx]), -1).reshape(-1).astype(np.float32),
        }
