"""Goal-only reference contact-phase proxy for the pinned F1 H10 tracker."""
from xml.etree import ElementTree

import torch
from torch import nn

import f1_unified_stack as S


VERSION = "sole_window_v1"
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
AXES = ("0 1 0", "1 0 0", "0 0 1", "0 1 0", "0 1 0", "1 0 0")


def sole_geometry():
    # Read constants once, not in forward. This reduced FK assumes identity body
    # rotations, zero joint anchors and the pinned six-hinge chains.
    if S.sha256(S.XML) != S.XML_SHA:
        raise ValueError("contact phase requires the pinned F1 MJCF")
    root = ElementTree.parse(S.XML).find("./worldbody/body[@name='base_link']")
    names, offsets, corners, radii = [], [], [], []
    for side in ("left", "right"):
        body = root
        leg_offsets = []
        for part, axis in zip(LEG, AXES):
            name = f"{side}_{part}"
            body = body.find(f"body[@name='{name}']")
            joint = body.find("joint")
            if joint.get("axis", "0 0 1") != axis:
                raise ValueError(f"unexpected F1 joint axis: {name}")
            names.append(joint.attrib["name"])
            leg_offsets.append(tuple(map(float, body.get("pos", "0 0 0").split())))
        offsets.append(leg_offsets)
        soles = [body.find(f"geom[@name='{side}_ankle_roll_sphere{i}']") for i in range(4)]
        corners.append([tuple(map(float, g.attrib["pos"].split())) for g in soles])
        radii.append([float(g.attrib["size"]) for g in soles])
    if tuple(names) != S.tables()[0][:12]:
        raise ValueError("contact phase requires the pinned F1 leg joint order")
    return offsets, corners, radii


class ReferenceContactPhase(nn.Module):
    """Each f+1..f+10 row: soft left/right support and their joint absence."""

    def __init__(self):
        super().__init__()
        for name, values in zip(("offsets", "corners", "radii"), sole_geometry()):
            self.register_buffer(name, torch.tensor(values, dtype=torch.float32), persistent=False)

    def sole_height(self, goal):
        """Lowest sole sphere per foot, relative to the current reference root z."""
        g = goal.reshape(-1, S.K, S.G // S.K)
        a, b = g[..., 7], g[..., 8]  # row 2 of the row-major first two rotation columns
        c = g[..., 3] * g[..., 6] - g[..., 4] * g[..., 5]  # third column via cross product
        q = g[..., 15:27].reshape(-1, S.K, 2, 6)
        # Current up in each future root's local frame, shared across both legs.
        up = torch.stack((a, b, c), -1).unsqueeze(-2).expand_as(q[..., :3])
        z = g[..., 2, None]
        s, t = q.sin(), q.cos()
        for i, axis in enumerate(AXES):
            z = z + (up * self.offsets[:, i]).sum(-1)
            x, y, w = up.unbind(-1)
            si, co = s[..., i], t[..., i]
            if axis == "1 0 0":
                row = (x, y * co + w * si, w * co - y * si)
            elif axis == "0 1 0":
                row = (x * co - w * si, y, w * co + x * si)
            else:
                row = (x * co + y * si, y * co - x * si, w)
            up = torch.stack(row, -1)
        sphere_z = z.unsqueeze(-1) + (up.unsqueeze(-2) * self.corners).sum(-1) - self.radii
        return sphere_z.amin(dim=-1)

    def forward(self, goal):
        z = self.sole_height(goal)
        clearance = z - z.amin(dim=(-2, -1), keepdim=True)
        dz = (z[:, 1:] - z[:, :-1]).abs()
        speed = torch.cat((dz, dz[:, -1:]), dim=1) / S.DT
        support = torch.sigmoid((0.025 - clearance) / 0.010) * torch.sigmoid((0.25 - speed) / 0.10)
        flight = (1.0 - support[..., 0]) * (1.0 - support[..., 1])
        return torch.cat((support, flight.unsqueeze(-1)), dim=-1)


class GroundHeightPhase(ReferenceContactPhase):
    """Ground-relative sole clearance only: no window minimum or speed suppression."""

    def forward(self, goal, ref_root_z):
        clearance = self.sole_height(goal) + ref_root_z[:, None, :]
        support = torch.sigmoid((0.025 - clearance) / 0.010)
        flight = (1.0 - support[..., 0]) * (1.0 - support[..., 1])
        return torch.cat((support, flight.unsqueeze(-1)), dim=-1)


class PhaseActor(nn.Module):
    """Frozen parent plus a shared reference phase → action residual."""

    phase_type = ReferenceContactPhase

    def __init__(self, parent):
        super().__init__()
        if parent.hist != S.H:
            raise ValueError("contact phase is supported only for H10")
        self.parent = parent.requires_grad_(False)
        self.phase = self.phase_type()
        self.residual = nn.Sequential(nn.Linear(S.K * 3, 32), nn.Tanh(), nn.Linear(32, S.J))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    @property
    def hist(self):
        return self.parent.hist

    @property
    def ref_off(self):
        return self.parent.ref_off

    @property
    def ref_q0(self):
        return self.parent.ref_q0

    @property
    def ref_alpha(self):
        return self.parent.ref_alpha

    def forward(self, obs_history, goal):
        return self.parent(obs_history, goal) + self.residual(self.phase(goal).flatten(1))


class GroundHeightActor(PhaseActor):
    phase_type = GroundHeightPhase
    requires_ref_root_z = True

    def forward(self, obs_history, goal, ref_root_z):
        return self.parent(obs_history, goal) + self.residual(self.phase(goal, ref_root_z).flatten(1))
