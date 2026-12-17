"""Left-right (sagittal-plane) mirror of states, actions and sim context, for world-model data augmentation.

The mirror is the reflection M = diag(1, -1, 1) of the world y axis: positions and linear velocities
map to M x, rotations to M R M, angular velocities (pseudo-vectors) to -M w, and joints to their
left/right partner, with the sign flipped for roll and yaw joints (and the waist's roll and yaw).
"""

from __future__ import annotations

import torch

from . import terrain
from .robot import RobotSpec

_FLIP_TYPES = ("roll", "yaw")


class Mirror:
    def __init__(self, robot: RobotSpec, xi_slices: dict, device: str, link_bodies: list[str] | None = None):
        names = list(robot.joint_names)
        self.link_perm = None
        if link_bodies:
            partners = [b.replace("left_", "@").replace("right_", "left_").replace("@", "right_") for b in link_bodies]
            self.link_perm = torch.tensor([link_bodies.index(p) if p in link_bodies else i for i, p in enumerate(partners)],
                                          device=device)
        perm, sign = [], []
        for n in names:
            partner = n.replace("left_", "@").replace("right_", "left_").replace("@", "right_")
            perm.append(names.index(partner))
            sign.append(-1.0 if any(f"_{t}_" in n for t in _FLIP_TYPES) else 1.0)
        self.perm = torch.tensor(perm, device=device)
        self.sign = torch.tensor(robot.mirror_sign or sign, device=device)
        self.M = torch.diag(torch.tensor([1.0, -1.0, 1.0], device=device))
        self.xi_slices = xi_slices
        known = {"friction", "joint_offset", "com", "payload", "terrain", "com_mass", "link_mass", "kp", "kd",
                 "armature", "damping", "effort", "solref", "imu_tilt", "gyro_bias", "torso_payload"}
        unknown = set(xi_slices) - known
        assert not unknown, f"mirror of sim-context entries {unknown} not defined"

    def joints(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.sign

    def state(self, S):
        p, R, v, w, q, qd = S
        M = self.M
        return (p @ M, M @ R @ M, v @ M, -(w @ M), self.joints(q), self.joints(qd))

    def xi(self, xi: torch.Tensor) -> torch.Tensor:
        out = xi.clone()
        sl = self.xi_slices["joint_offset"]
        out[..., sl] = self.joints(xi[..., sl])
        c = self.xi_slices["com"]
        out[..., c.start + 1] = -xi[..., c.start + 1]  # lateral COM offset
        if "payload" in self.xi_slices:  # left / right wrist
            out[..., self.xi_slices["payload"]] = xi[..., self.xi_slices["payload"]].flip(-1)
        if "terrain" in self.xi_slices:
            out[..., self.xi_slices["terrain"]] = terrain.mirror(xi[..., self.xi_slices["terrain"]])
        # F1 DR entries: per-joint scalars take the left/right permutation without a sign; scalars are invariant
        for name in ("kp", "kd", "armature", "damping", "effort"):
            if name in self.xi_slices:
                out[..., self.xi_slices[name]] = xi[..., self.xi_slices[name]][..., self.perm]
        if "link_mass" in self.xi_slices and self.link_perm is not None:
            out[..., self.xi_slices["link_mass"]] = xi[..., self.xi_slices["link_mass"]][..., self.link_perm]
        if "imu_tilt" in self.xi_slices:
            s = self.xi_slices["imu_tilt"]
            out[..., s] = torch.stack((-xi[..., s.start], xi[..., s.start + 1]), -1)
        if "gyro_bias" in self.xi_slices:
            s = self.xi_slices["gyro_bias"]
            out[..., s] = torch.stack((-xi[..., s.start], xi[..., s.start + 1], -xi[..., s.start + 2]), -1)
        return out
