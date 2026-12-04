#!/usr/bin/env python3
"""Reference sources for the 50 Hz stream (tools/f1_ref_stream.RefStream) and the switching manager.

Sources
  LocoGenSource  the conditional generator (tools/f1_locogen.py): phase / cadence advanced per frame, root xy and
                 yaw integrated from the filtered command, body from the network (the root path is imposed).
  ClipSource     playback of a PartyMimic motion npz, re-anchored to the reference root at the switch (xy + yaw),
                 optionally holding the last frame when the clip ends.
ReferenceManager
  holds the live RefStream, the active source and inertialisation offsets (Bollo, GDC 2018): at a switch the
  joint-angle / root-height / tilt difference between the last pose and the new source's pose is recorded and
  added back with a critically damped decay, so the stream the tracker sees is continuous; the policy's goal
  window changes smoothly instead of jumping. Timeline events (frame index in stream time):
     {"f": 100, "cmd": [vx, vy, wz], "mode": "auto"|"walk"|"run"|"stand"}   generator command
     {"f": 250, "play": "<clip stem>", "dir": "<motion dir>", "entry": 0}   switch to clip playback
     {"f": 600, "release": true}                                           back to the generator
     {"f": 700, "label": "segment name"}                                   segment label for the metrics
"""
from __future__ import annotations

import numpy as np

from f1_ref_stream import CONTROL_DT as DT, RefStream, load_motion_npz, mat_to_quat, quat_to_mat, yaw_mat

NJ = 29
WALK_RUN_ON = 1.5   # auto mode: run above this speed (m/s)
WALK_RUN_OFF = 1.2  # ... walk below this speed (hysteresis)


def rot_z(psi):
    c, s = np.cos(psi), np.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def rpy_to_R(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class CommandFilter:
    """slew-rate limited command + mode resolution (explicit or auto by speed with hysteresis)."""

    ACC = np.array([1.0, 0.8, 2.0])  # m/s^2, m/s^2, rad/s^2

    def __init__(self):
        self.cmd = np.zeros(3)
        self.mode = "stand"
        self.target = np.zeros(3)
        self.request = "stand"

    def set(self, cmd, mode):
        self.target = np.asarray(cmd, np.float64)
        self.request = mode

    def step(self):
        self.cmd += np.clip(self.target - self.cmd, -self.ACC * DT, self.ACC * DT)
        speed = float(np.hypot(self.cmd[0], self.cmd[1]))
        if self.request == "auto":
            if speed >= WALK_RUN_ON:
                self.mode = "run"
            elif speed <= WALK_RUN_OFF:
                self.mode = "walk"
            # in between: keep the current gait mode
        else:
            self.mode = self.request
        if speed < 0.15 and abs(self.cmd[2]) < 0.25:
            self.mode = "stand"  # no gait at (near) zero speed, whatever was requested
        return self.cmd, self.mode


class Inertializer:
    """offsets decaying with a critically damped profile (1 + w t) exp(-w t); w = 4.74 / T_blend leaves 5 % at T_blend."""

    def __init__(self, T_blend=0.6):
        self.w = 4.74 / T_blend
        self.t0 = -1e9
        self.q = np.zeros(NJ)
        self.z = self.roll = self.pitch = 0.0

    def set(self, q_off, z_off, roll_off, pitch_off, f):
        self.q, self.z, self.roll, self.pitch = q_off, z_off, roll_off, pitch_off
        self.t0 = f

    def __call__(self, f):
        t = max(f - self.t0, 0) * DT
        k = (1 + self.w * t) * np.exp(-self.w * t)
        return self.q * k, self.z * k, self.roll * k, self.pitch * k


class LocoGenSource:
    def __init__(self, runtime, root_vel="centered"):
        self.rt = runtime
        self.root_vel = root_vel
        self.filter = CommandFilter()
        self.phase = 0.0
        self.psi = 0.0
        self.pos = np.array([0.0, 0.0, 0.6])
        self.cadence = 0.0
        self.v_hat_smooth = np.zeros(3)
        self.last = None  # last produced frame (p, quat, q, info)

    def reset_pose(self, p, quat, phase=None, q_ref=None):
        """start from an existing reference pose (after a clip): position / yaw taken over, phase by search."""
        self.pos = np.array(p, np.float64)
        self.psi = np.arctan2(quat_to_mat(quat)[1, 0], quat_to_mat(quat)[0, 0])
        self.phase = 0.0
        if q_ref is not None:
            cmd, mode = self.filter.cmd, self.filter.mode
            mode = "stand" if mode == "stand" else mode
            best = (1e9, 0.0)
            for ph in np.linspace(0, 1, 24, endpoint=False):
                out = self.rt.step(ph, self.cadence_for(mode), cmd, mode)
                err = float(np.abs(out["q"] - q_ref).mean())
                if err < best[0]:
                    best = (err, ph)
            self.phase = best[1]
        self.v_hat_smooth = None

    def cadence_for(self, mode):
        speed = float(np.hypot(self.filter.cmd[0], self.filter.cmd[1]))
        c = self.rt.cadence_for(mode, speed) if mode != "stand" else 0.0
        self.cadence += np.clip(c - self.cadence, -2.0 * DT, 2.0 * DT)  # cadence changes over ~0.5 s
        return self.cadence

    def step(self):
        cmd, mode = self.filter.step()
        cad = self.cadence_for(mode)
        cmd_in = np.zeros(3) if mode == "stand" else cmd  # the idle pose must not depend on a residual wz
        out = self.rt.step(self.phase % 1.0, cad, cmd_in, mode)
        if self.root_vel == "impose":
            v = cmd.copy()
        elif self.root_vel == "net":
            v = out["v"].copy()
        else:  # centred: the network's step-locked fluctuation around its 1 s mean, centred on the command
            if self.v_hat_smooth is None:
                self.v_hat_smooth = out["v"].copy()
            self.v_hat_smooth += np.clip(out["v"] - self.v_hat_smooth, -np.array([0.6, 0.4, 1.0]) * DT, np.array([0.6, 0.4, 1.0]) * DT)
            v = cmd + np.clip(out["v"] - self.v_hat_smooth, -np.array([0.3, 0.3, 0.5]), np.array([0.3, 0.3, 0.5]))
        self.psi = wrap(self.psi + v[2] * DT)
        self.pos[:2] += rot_z(self.psi)[:2, :2] @ v[:2] * DT
        self.pos[2] = out["z"]
        if mode != "stand":
            self.phase += cad * DT / 2  # phase is per gait CYCLE (two steps), cadence is steps per second
        R = rpy_to_R(out["roll"], out["pitch"], self.psi)
        quat = mat_to_quat(R)
        self.last = (self.pos.copy(), quat, out["q"].astype(np.float64), {"mode": mode, "cmd": cmd.copy(), "cmd_target": self.filter.target.copy(), "v": v,
                                                                      "contact": out["contact"], "phase": self.phase % 1.0, "cadence": cad})
        return self.last


class ClipSource:
    def __init__(self, root_p, root_quat, q, hold=True):
        self.p0, self.q0, self.j0 = root_p.astype(np.float64), root_quat.astype(np.float64), q.astype(np.float64)
        self.hold = hold
        self.i = 0
        self.anchor = None

    @classmethod
    def from_file(cls, path, hold=True):
        p, quat, j, _ = load_motion_npz(path)
        return cls(p, quat, j, hold)

    def anchor_to(self, p_cur, quat_cur, entry=0):
        """re-anchor: the clip's frame ``entry`` is placed at the current reference root (xy + yaw; height kept)."""
        entry = int(np.clip(entry, 0, len(self.p0) - 1))
        R_cur = quat_to_mat(quat_cur)
        psi_cur = np.arctan2(R_cur[1, 0], R_cur[0, 0])
        R_e = quat_to_mat(self.q0[entry])
        psi_e = np.arctan2(R_e[1, 0], R_e[0, 0])
        dpsi = wrap(psi_cur - psi_e)
        self.Rz = rot_z(dpsi)
        self.dxy = np.asarray(p_cur[:2]) - (self.Rz @ self.p0[entry])[:2]
        self.dz = float(p_cur[2]) - float(self.p0[entry][2]) if p_cur is not None else 0.0
        self.i = entry
        self.entry = entry
        self.anchor = (dpsi, self.dxy.copy(), self.dz)
        return self.frame(entry)

    def frame(self, i):
        i = min(i, len(self.p0) - 1)
        p = self.Rz @ self.p0[i] + np.array([self.dxy[0], self.dxy[1], 0.0])
        p[2] = self.p0[i][2] + self.dz
        R = self.Rz @ quat_to_mat(self.q0[i])
        return p, mat_to_quat(R), self.j0[i].astype(np.float64), {"clip_i": i, "clip_end": i >= len(self.p0) - 1}

    def step(self):
        if not self.hold and self.i >= len(self.p0) - 1:
            return None
        out = self.frame(self.i)
        self.i += 1
        return out


class ReferenceManager:
    """produces the live reference stream frame by frame; the tracker consumes goal(f) for its current frame f."""

    def __init__(self, generator: LocoGenSource, K=10, T_blend=0.6):
        self.gen = generator
        self.stream = RefStream(K=K, finite=False, maxlen=4000)
        self.inert = Inertializer(T_blend)
        self.clip = None
        self.n = 0  # frames produced
        self.events = []
        self.log = []
        self.frames_info = []
        self.last_frame = None
        self.need_offset = False
        self.hold_until = -1
        self.last_mode = None

    def add_events(self, events):
        self.events = sorted(events, key=lambda e: e["f"])
        self.pending = list(self.events)

    def _switch_to_clip(self, ev):
        p_cur, quat_cur, q_cur, _ = self.last_frame
        self.clip = ClipSource.from_file(f"{ev['dir']}/{ev['play']}.npz", hold=ev.get("hold", True))
        entry = ev.get("entry", 0)
        if entry == "best":  # the clip frame closest to the current pose (mean joint distance), at least 1 s before the end
            dist = np.abs(self.clip.j0[: max(len(self.clip.j0) - 50, 1)] - q_cur[None]).mean(1)
            entry = int(np.argmin(dist))
        self.clip.anchor_to(p_cur, quat_cur, entry)
        if ev.get("blend"):
            self.inert.w = 4.74 / float(ev["blend"])
        self.need_offset = True
        self.log.append({"f": self.n, "event": "play", "clip": ev["play"], "entry": self.clip.entry, "entry_pose_dist_rad": float(np.abs(self.clip.j0[self.clip.entry] - q_cur).mean())})

    def _release(self, ev):
        """back to the generator. ``settle`` (s): stand still (zero command, stand mode) for that long before the
        pending command applies, so the robot first recovers a standing pose and then starts walking."""
        p, quat, q, _ = self.last_frame
        self.clip = None
        if ev.get("settle"):
            self.gen.filter.set([0.0, 0.0, 0.0], "stand")
            self.hold_until = self.n + int(round(float(ev["settle"]) / DT))
            self.log.append({"f": self.n, "event": "release", "settle_s": ev["settle"]})
        else:
            self.log.append({"f": self.n, "event": "release"})
        self.gen.reset_pose(p, quat, q_ref=q)
        if ev.get("blend"):
            self.inert.w = 4.74 / float(ev["blend"])
        self.need_offset = True

    def _apply_inertialization(self, p_new, quat_new, q_new):
        """offset = last pose - new pose (joints, height, tilt); added back with decay so frame n equals the last pose."""
        p_cur, quat_cur, q_cur, _ = self.last_frame
        Rc, Rn = quat_to_mat(quat_cur), quat_to_mat(quat_new)
        Hc, Hn = yaw_mat(Rc[None])[0], yaw_mat(Rn[None])[0]
        Tc, Tn = Hc.T @ Rc, Hn.T @ Rn

        def rp(T):
            return np.arctan2(T[2, 1], T[2, 2]), np.arctan2(-T[2, 0], np.hypot(T[2, 1], T[2, 2]))
        rc, pc = rp(Tc)
        rn, pn = rp(Tn)
        self.inert.set(q_cur - q_new, p_cur[2] - p_new[2], wrap(rc - rn), pc - pn, self.n)

    def _produce(self):
        while self.pending and self.pending[0]["f"] <= self.n:
            ev = self.pending.pop(0)
            if "cmd" in ev and self.hold_until > ev["f"]:
                ev = dict(ev)  # command asked during the settle: apply it when the settle ends
                ev["f"] = self.hold_until
                self.pending.insert(0, ev)
                self.pending.sort(key=lambda e: e["f"])
                continue
            if "cmd" in ev:
                self.gen.filter.set(ev["cmd"], ev.get("mode", "auto"))
            if "play" in ev:
                self._switch_to_clip(ev)
            if ev.get("release"):
                self._release(ev)
            if "label" in ev:
                self.log.append({"f": self.n, "event": "label", "label": ev["label"]})
        if self.clip is not None:
            out = self.clip.step()
            if out is None:  # clip finished without hold: back to the generator for this frame
                self._release({"release": True})
                out = self.gen.step()
        else:
            out = self.gen.step()
        p, quat, q, info = out
        if getattr(self.gen, "jump", False):  # clip switch / loop of a non-parametric source
            self.need_offset = True
            self.gen.jump = False
        # a gait-mode change inside the generator (walk <-> run, -> stand, stand -> walk) is a pose jump too:
        # inertialise it like a source switch so the tracker's goal window stays continuous
        if self.clip is None and self.last_mode is not None and info.get("mode") != self.last_mode:
            self.need_offset = True
            self.log.append({"f": self.n, "event": "mode", "from": self.last_mode, "to": info.get("mode")})
        self.last_mode = info.get("mode") if self.clip is None else None
        if self.need_offset and self.last_frame is not None:
            self._apply_inertialization(p, quat, q)
            self.need_offset = False
        dq, dz, dr, dp = self.inert(self.n)
        q = q + dq
        p = p.copy()
        p[2] += dz
        if dr or dp:
            H = yaw_mat(quat_to_mat(quat)[None])[0]
            T = H.T @ quat_to_mat(quat)
            roll = np.arctan2(T[2, 1], T[2, 2]) + dr
            pitch = np.arctan2(-T[2, 0], np.hypot(T[2, 1], T[2, 2])) + dp
            psi = np.arctan2(quat_to_mat(quat)[1, 0], quat_to_mat(quat)[0, 0])
            quat = mat_to_quat(rpy_to_R(roll, pitch, psi))
        info = dict(info)
        info.update({"src": "clip" if self.clip is not None else "gen", "f": self.n})
        self.last_frame = (p, quat, q, info)
        self.frames_info.append(info)
        self.stream.push(p[None], quat[None], q[None])
        self.n += 1

    def ensure(self, f):
        """produce frames until the goal of frame f is final (f + K + 1)."""
        while self.n <= f + self.stream.K + 1:
            self._produce()

    def frame_info(self, f):
        return self.frames_info[f]
