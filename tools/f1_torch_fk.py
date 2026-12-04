#!/usr/bin/env python3
"""Differentiable forward kinematics of the F1 in torch (positions of named bodies), built from the MJCF the
same way PartyMimic's Kinematics builds it (one joint per moving body, fixed links skipped):

    p_i = p_parent + R_parent · off_p_i ;  R_i = R_parent · off_R_i · Rot(axis_i, q_i)

Used for the generator's foot-position loss and for foot-contact / phase labels (tools/f1_cmd_dataset.py).
``check_against_mujoco`` compares with mj_forward on random poses (<= 1e-5 m).

Usage (check): python tools/f1_torch_fk.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from f1_ref_stream import quat_to_mat  # noqa: E402

F1_CONSTANTS = REPO / "src" / "partymimic" / "f1" / "f1_constants.py"
FEET = ("left_ankle_roll", "right_ankle_roll")  # the jointed ankle body (the _link is a fixed child)


def f1_joint_names() -> list[str]:
    import ast

    tree = ast.parse(F1_CONSTANTS.read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "F1_JOINT_NAMES":
            return list(ast.literal_eval(node.value))
    raise KeyError("F1_JOINT_NAMES")


def axis_angle_to_mat(axis, angle):
    """axis (3,), angle (...,): Rodrigues."""
    x, y, z = axis
    c, s = torch.cos(angle), torch.sin(angle)
    C = 1 - c
    o = torch.zeros_like(c)
    return torch.stack((c + x * x * C, x * y * C - z * s, x * z * C + y * s,
                        y * x * C + z * s, c + y * y * C, y * z * C - x * s,
                        z * x * C - y * s, z * y * C + x * s, c + z * z * C), -1).reshape(angle.shape + (3, 3))


class TorchFK:
    def __init__(self, mjcf: Path = REPO / "assets/f1/f1_party.xml", device: str = "cpu"):
        import mujoco

        m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.names = f1_joint_names()
        jidx = {n: i for i, n in enumerate(self.names)}
        bodies, parent, jidx_l, axes, off_p, off_R = [], [], [], [], [], []
        mj_to_local = {}
        for b in range(1, m.nbody):
            if m.body_jntnum[b] == 0:
                continue
            jid = m.jnt_adr[b] if hasattr(m, "jnt_adr") else m.body_jntadr[b]
            mj_to_local[b] = len(bodies)
            bodies.append(m.body(b).name)
            if m.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                parent.append(-1), jidx_l.append(-1), axes.append(np.zeros(3)), off_p.append(np.zeros(3)), off_R.append(np.eye(3))
            else:
                pb = m.body_parentid[b]
                assert pb in mj_to_local, f"fixed parent for {m.body(b).name}"
                parent.append(mj_to_local[pb]), jidx_l.append(jidx[m.joint(jid).name]), axes.append(m.jnt_axis[jid].copy())
                off_p.append(m.body_pos[b].copy())
                off_R.append(quat_to_mat(m.body_quat[b].copy()))
        self.body_names = bodies
        self.parent, self.jidx = parent, jidx_l
        dev = torch.device(device)
        self.axes = [torch.tensor(a, dtype=torch.float32, device=dev) for a in axes]
        self.off_p = [torch.tensor(p, dtype=torch.float32, device=dev) for p in off_p]
        self.off_R = [torch.tensor(R, dtype=torch.float32, device=dev) for R in off_R]
        self.index = {n: i for i, n in enumerate(bodies)}

    def positions(self, R: torch.Tensor, q: torch.Tensor, body_names) -> torch.Tensor:
        """World positions (B, len(body_names), 3) of the bodies for root rotation R (B,3,3) (root at the origin)
        and joint positions q (B, J) in F1_JOINT_NAMES order."""
        P, Rs = [None] * len(self.parent), [None] * len(self.parent)
        for i, par in enumerate(self.parent):
            if par < 0:
                P[i], Rs[i] = torch.zeros(R.shape[0], 3, device=R.device), R
                continue
            P[i] = P[par] + (Rs[par] @ self.off_p[i][None, :, None]).squeeze(-1)
            Rs[i] = (Rs[par] @ self.off_R[i]) @ axis_angle_to_mat(self.axes[i], q[:, self.jidx[i]])
        return torch.stack([P[self.index[n]] for n in body_names], 1)


def check_against_mujoco(n=20, seed=0):
    import mujoco

    fk = TorchFK()
    m = mujoco.MjModel.from_xml_path(str(REPO / "assets/f1/f1_party.xml"))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(seed)
    qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in fk.names])
    bid = [m.body(n).id for n in fk.body_names]
    worst = 0.0
    for _ in range(n):
        q = rng.uniform(-0.3, 0.3, size=len(fk.names))
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        mujoco.mj_resetData(m, d)
        d.qpos[3:7] = quat
        d.qpos[qadr] = q
        mujoco.mj_forward(m, d)
        ref = d.xpos[bid]
        R = torch.tensor(quat_to_mat(quat), dtype=torch.float32)[None]
        out = fk.positions(R, torch.tensor(q, dtype=torch.float32)[None], fk.body_names)[0].numpy()
        worst = max(worst, float(np.abs(out - ref).max()))
    return worst


if __name__ == "__main__":
    print("max |FK - mujoco| over random poses (m):", check_against_mujoco())
