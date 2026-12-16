#!/usr/bin/env python3
"""F1 ankle pitch / roll coupled limit region (the real robot's "diamond"): ONE definition shared by the
retargeter, the nine motion gates, the training model and the CPU / native replays (2026-12-16).

Why: the F1 ankle is a parallel 2-DOF linkage (2 x EC-A4315). Its reachable (pitch, roll) set is NOT the square
of two independent joint ranges that the vendor URDF / MJCF encode (+-0.5236 rad each), but a coupled region
whose specification comes from the real robot (kept in a JSON spec file; this tool never guesses it). MuJoCo's
native joint limits are single-axis intervals, so the coupled region is represented here with **limited fixed
tendons**: a fixed tendon is a linear combination of joint angles, L = a_p * q_pitch + a_r * q_roll, and a
limited tendon acts as a hard stop on L — a half-plane a . x <= c in the (pitch, roll) plane. A diamond
|x - c|_1,w <= 1 is the intersection of four half-planes = two opposite pairs = two tendons
(p / a + r / b in [-1, 1] and p / a - r / b in [-1, 1] for a centred diamond). Tendon limits are part of
MuJoCo's constraint solver (CPU MuJoCo and MuJoCo-Warp 3.11 both implement mjCNSTR_LIMIT_TENDON), so the same
MJCF gives the training stack, the CPU deploy-graph replay and the native replay the same hard stop, while the
retargeter projects the reference into the same region with a safety margin.

Spec file (JSON, rad):
  {
    "version": 1, "name": "...", "source": "...", "units": "rad", "safety_margin": 0.02,
    "left":  {"type": "diamond", "center": [0.0, 0.0], "half": [a_pitch, a_roll]},
    "right": {"type": "polygon", "vertices": [[p, r], ...]}                 # convex, any orientation
    # or   {"type": "halfplanes", "A": [[ap, ar], ...], "c": [c1, ...]}    # A . (p, r) <= c
  }
  * "safety_margin" (rad, Euclidean, >= 0): the hard gate for the reference requires margin >= safety_margin
    (the region shrunk by this distance); the physics constraint uses the region itself (not shrunk) so that
    the mechanism - not the gate - defines the unreachable set, exactly like the real linkage.
Coordinates: x = (ankle_pitch, ankle_roll) in rad, joint order = (pitch, roll).

CLI:
  python tools/f1_ankle_diamond.py --spec S.json --check-npz motion.npz [--json out.json] [--plot out.png]
      hard gate of a reference / rollout npz (joint_pos in F1_JOINT_NAMES order, or 'joint_names' inside):
      per side: frames, violations (margin < 0), min margin (rad, Euclidean), min normalised margin,
      frames below the safety margin, worst frame.
  python tools/f1_ankle_diamond.py --spec S.json --write-mjcf assets/f1/f1_party.xml out.xml
      the same MJCF with the <tendon> block appended (for tools that take --mjcf).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SIDES = ("left", "right")
ANKLE = {"pitch": "ankle_pitch_joint", "roll": "ankle_roll_joint"}
BIG = 1.0e3  # the unused bound of a one-sided tendon limit (tendon lengths are O(1))


# ----------------------------------------------------------------------------- geometry: convex region
def _halfplanes_from_polygon(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward unit normals and offsets of a convex polygon's edges (any orientation)."""
    v = np.asarray(v, float)
    n = len(v)
    e = np.roll(v, -1, axis=0) - v
    area = 0.5 * float(np.sum(v[:, 0] * np.roll(v[:, 1], -1) - np.roll(v[:, 0], -1) * v[:, 1]))
    # outward normal of edge (p_i -> p_{i+1}) is (dy, -dx) for CCW (area > 0), (-dy, dx) for CW
    nrm = np.stack([e[:, 1], -e[:, 0]], 1) * np.sign(area)
    ln = np.linalg.norm(nrm, axis=1)
    ok = ln > 1e-12
    nrm, v0 = nrm[ok] / ln[ok, None], v[np.flatnonzero(ok)]
    return nrm, np.einsum("ij,ij->i", nrm, v0)


def _clip_polygon(poly: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman: keep A . x <= c of a convex polygon (vertices, Nx2)."""
    out = np.asarray(poly, float)
    for a, ci in zip(A, c):
        if len(out) == 0:
            break
        d = out @ a - ci
        nxt = np.roll(out, -1, axis=0)
        dn = np.roll(d, -1)
        res = []
        for i in range(len(out)):
            if d[i] <= 0:
                res.append(out[i])
            if (d[i] <= 0) != (dn[i] <= 0):
                t = d[i] / (d[i] - dn[i])
                res.append(out[i] + t * (nxt[i] - out[i]))
        out = np.array(res) if res else np.zeros((0, 2))
    return out


def _project_to_polygon(x: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Euclidean projection of points x (T,2) onto a convex polygon (vertices, Nx2): (projected, distance)."""
    x = np.asarray(x, float).reshape(-1, 2)
    best, bd = None, None
    V = np.asarray(poly, float)
    E = np.roll(V, -1, axis=0) - V
    for v, e in zip(V, E):
        ee = float(e @ e)
        t = 0.0 if ee < 1e-18 else np.clip(((x - v) @ e) / ee, 0.0, 1.0)
        p = v + t[:, None] * e
        d = np.linalg.norm(p - x, axis=1)
        if best is None:
            best, bd = p, d
        else:
            m = d < bd
            best[m], bd[m] = p[m], d[m]
    return best, bd


@dataclass
class AnkleRegion:
    """Convex coupled-limit region of one ankle in the (pitch, roll) plane: A . x <= c, rows unit-normalised."""
    side: str
    A: np.ndarray
    c: np.ndarray
    kind: str = "halfplanes"
    label: str = ""
    raw: dict = field(default_factory=dict)
    # constraint parameters of the tendon limit (same role as the joint-limit solref / solimp). Stiffer than MuJoCo's
    # defaults (0.02 / 0.9-0.95) to represent the mechanical stop of the linkage: with the ankle PD (kp 60 / 45) pushing
    # at the far square corner the penetration is 0.014 rad instead of 0.032; with a moderate target 0.004 rad. The
    # time constant 0.01 s = 2 x the 5 ms physics substep (MuJoCo's recommended minimum).
    limit_solref: tuple = (0.01, 1.0)
    limit_solimp: tuple = (0.95, 0.99, 0.001, 0.5, 2.0)  # dmin, dmax, width, midpoint, power

    @classmethod
    def from_spec_entry(cls, side: str, e: dict) -> "AnkleRegion":
        t = e.get("type")
        if t == "diamond":
            cp, cr = map(float, e.get("center", [0.0, 0.0]))
            a, b = map(float, e["half"])
            if a <= 0 or b <= 0:
                raise ValueError("diamond half widths must be > 0")
            # |p - cp| / a + |r - cr| / b <= 1 : (s_p p / a + s_r r / b) <= 1 + s_p cp / a + s_r cr / b
            A = np.array([[1 / a, 1 / b], [1 / a, -1 / b], [-1 / a, 1 / b], [-1 / a, -1 / b]])
            c = np.array([1 + cp / a + cr / b, 1 + cp / a - cr / b, 1 - cp / a + cr / b, 1 - cp / a - cr / b])
            ln = np.linalg.norm(A, axis=1)
            reg = cls(side, A / ln[:, None], c / ln, "diamond", json.dumps(e, sort_keys=True), dict(e))
            reg.center = np.array([cp, cr])
            reg.half = np.array([a, b])
            return reg
        if t == "polygon":
            A, c = _halfplanes_from_polygon(np.asarray(e["vertices"], float))
            return cls(side, A, c, "polygon", json.dumps(e["vertices"]), dict(e))
        if t == "halfplanes":
            A, c = np.asarray(e["A"], float), np.asarray(e["c"], float)
            ln = np.linalg.norm(A, axis=1)
            return cls(side, A / ln[:, None], c / ln, "halfplanes", json.dumps(e, sort_keys=True), dict(e))
        raise ValueError(f"unknown ankle region type {t!r} (diamond | polygon | halfplanes)")

    # --- geometry -------------------------------------------------------------------
    def vertices(self, square: tuple[float, float, float, float] | None = None) -> np.ndarray:
        """Vertices of the region (optionally intersected with the square (lo_p, hi_p, lo_r, hi_r))."""
        big = 10.0
        if square is not None:
            lo_p, hi_p, lo_r, hi_r = square
            poly = np.array([[lo_p, lo_r], [hi_p, lo_r], [hi_p, hi_r], [lo_p, hi_r]], float)
        else:
            poly = np.array([[-big, -big], [big, -big], [big, big], [-big, big]], float)
        return _clip_polygon(poly, self.A, self.c)

    def margin(self, x: np.ndarray) -> np.ndarray:
        """Signed Euclidean distance to the boundary (>= 0 inside); x (..., 2) = (pitch, roll)."""
        x = np.asarray(x, float)
        return (self.c[None, :] - x.reshape(-1, 2) @ self.A.T).min(1).reshape(x.shape[:-1])

    def shrunk(self, m: float) -> "AnkleRegion":
        """The same region moved inward by m (Euclidean): every half-plane offset c -> c - m."""
        import copy
        r = copy.copy(self)
        r.c = self.c - m
        return r

    def project(self, x: np.ndarray, square: tuple[float, float, float, float] | None = None,
                mode: str = "euclid") -> tuple[np.ndarray, np.ndarray]:
        """Closest feasible point (region [and square]) for every x (T, 2): (projected, moved distance)."""
        x = np.asarray(x, float).reshape(-1, 2)
        x0 = x
        if square is not None:
            lo_p, hi_p, lo_r, hi_r = square
            x = np.clip(x, [lo_p, lo_r], [hi_p, hi_r])
        inside = self.margin(x) >= 0
        if mode == "radial" and self.kind == "diamond":
            # shrink towards the centre along the ray (keeps the pitch/roll ratio of the ankle motion)
            cen = getattr(self, "center", np.zeros(2))
            half = getattr(self, "half", np.ones(2))
            l1 = np.abs(x - cen) @ (1.0 / half)
            s = np.where(l1 > 1.0, 1.0 / np.maximum(l1, 1e-12), 1.0)
            p = cen + (x - cen) * s[:, None]
            if square is not None:
                p = np.clip(p, [lo_p, lo_r], [hi_p, hi_r])
        else:
            poly = self.vertices(square)
            if len(poly) < 3:
                raise ValueError(f"{self.side}: region intersected with the square is empty / degenerate")
            p, _ = _project_to_polygon(x, poly)
        p[inside] = x[inside]
        return p, np.linalg.norm(p - x0, axis=1)  # moved distance from the ORIGINAL point

    # --- MuJoCo representation: limited fixed tendons ---------------------------------
    def tendons(self) -> list[dict]:
        """One limited fixed tendon per pair of opposite half-planes (a . x <= c1, -a . x <= c2 -> range [-c2, c1]);
        unpaired half-planes get a one-sided range with the unused bound at +-BIG."""
        out, used = [], np.zeros(len(self.c), bool)
        for i in range(len(self.c)):
            if used[i]:
                continue
            j = np.flatnonzero((self.A @ self.A[i] < -1 + 1e-9) & ~used)
            j = j[j != i]
            if len(j):
                j = j[0]
                used[i] = used[j] = True
                lo, hi = -float(self.c[j]), float(self.c[i])
            else:
                used[i] = True
                lo, hi = -BIG, float(self.c[i])
            out.append(dict(name=f"{self.side}_ankle_region_t{len(out)}", coef=self.A[i].tolist(), range=[lo, hi]))
        # normalise the order so the same region always gives the same tendon list
        out.sort(key=lambda d: (-d["coef"][0], -d["coef"][1]))
        for k, d in enumerate(out):
            d["name"] = f"{self.side}_ankle_region_t{k}"
        return out

    def add_to_mjspec(self, spec, joints: dict[str, str]) -> list[str]:
        """Add the tendons to a mujoco.MjSpec (training entity, native replay). joints = {'pitch': name, 'roll': name}."""
        names = []
        for t in self.tendons():
            ten = spec.add_tendon()
            ten.name = t["name"]
            ten.wrap_joint(joints["pitch"], t["coef"][0])
            ten.wrap_joint(joints["roll"], t["coef"][1])
            ten.limited = 1  # mjLIMITED_TRUE
            ten.range = t["range"]
            ten.solref_limit = self.limit_solref
            ten.solimp_limit = self.limit_solimp
            names.append(t["name"])
        return names

    def add_to_etree(self, root: ET.Element, joints: dict[str, str]) -> str:
        """Append a <tendon> block to an ElementTree root of an MJCF; returns the block's XML text."""
        ten_root = root.find("tendon")
        if ten_root is None:
            ten_root = ET.Element("tendon")
            act = root.find("actuator")
            if act is not None:
                root.insert(list(root).index(act), ten_root)
            else:
                root.append(ten_root)
        for t in self.tendons():
            f = ET.SubElement(ten_root, "fixed", name=t["name"], limited="true",
                              range=f"{t['range'][0]:.9g} {t['range'][1]:.9g}",
                              solreflimit=" ".join(f"{v:9g}" for v in self.limit_solref),
                              solimplimit=" ".join(f"{v:9g}" for v in self.limit_solimp))
            ET.SubElement(f, "joint", joint=joints["pitch"], coef=f"{t['coef'][0]:.9g}")
            ET.SubElement(f, "joint", joint=joints["roll"], coef=f"{t['coef'][1]:.9g}")
        return ET.tostring(ten_root, encoding="unicode")


# ----------------------------------------------------------------------------- the spec file
@dataclass
class AnkleRegionSpec:
    path: Path
    name: str
    source: str
    safety_margin: float
    regions: dict[str, AnkleRegion]
    sha256: str
    joint_names: dict[str, str] = field(default_factory=lambda: {s: {k: f"{s}_{v}" for k, v in ANKLE.items()} for s in SIDES})

    @classmethod
    def load(cls, path: str | Path) -> "AnkleRegionSpec":
        path = Path(path)
        raw = path.read_bytes()
        d = json.loads(raw)
        if int(d.get("version", 0)) != 1:
            raise ValueError(f"{path}: unsupported spec version {d.get('version')!r}")
        units = d.get("units", "rad")
        if units != "rad":
            raise ValueError(f"{path}: units must be rad (got {units!r})")
        m = float(d.get("safety_margin", 0.0))
        if m < 0:
            raise ValueError("safety_margin must be >= 0")
        regs = {s: AnkleRegion.from_spec_entry(s, d[s]) for s in SIDES}
        solref, solimp = d.get("tendon_solref"), d.get("tendon_solimp")
        if solref is not None or solimp is not None:
            for s in SIDES:
                regs[s].limit_solref = tuple(float(v) for v in (solref or regs[s].limit_solref))
                regs[s].limit_solimp = tuple(float(v) for v in (solimp or regs[s].limit_solimp))
        for s in SIDES:  # the default joint pose must be feasible (otherwise q0 itself violates the region)
            if regs[s].margin(np.zeros(2)) <= m:
                raise ValueError(f"{path}: {s} region does not contain (0, 0) with the safety margin {m}")
        return cls(path, str(d.get("name", path.stem)), str(d.get("source", "")), m, regs, hashlib.sha256(raw).hexdigest())

    def summary(self) -> dict:
        return dict(name=self.name, source=self.source, safety_margin_rad=self.safety_margin, sha256=self.sha256[:16],
                    path=str(self.path), kinds={s: self.regions[s].kind for s in SIDES},
                    tendon_solref=list(self.regions["left"].limit_solref), tendon_solimp=list(self.regions["left"].limit_solimp))

    def square_of(self, joint_ranges: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float, float, float]]:
        """(lo_p, hi_p, lo_r, hi_r) per side from a {joint_name: (lo, hi)} table."""
        return {s: (*joint_ranges[f"{s}_ankle_pitch_joint"], *joint_ranges[f"{s}_ankle_roll_joint"]) for s in SIDES}


# ----------------------------------------------------------------------------- the gate
def ankle_columns(joint_names: list[str], side: str) -> tuple[int, int]:
    return joint_names.index(f"{side}_ankle_pitch_joint"), joint_names.index(f"{side}_ankle_roll_joint")


def region_stats(spec: AnkleRegionSpec, q: np.ndarray, joint_names: list[str]) -> dict:
    """Per-side margin statistics of a (T, J) joint trajectory."""
    out = {}
    for s in SIDES:
        ip, ir = ankle_columns(joint_names, s)
        x = q[:, [ip, ir]].astype(float)
        m = spec.regions[s].margin(x)
        viol = m < 0
        low = m < spec.safety_margin - 1e-6  # 1e-6: a point projected onto the shrunk boundary sits at margin == safety_margin
        i = int(np.argmin(m))
        out[s] = dict(
            frames=int(len(x)), violations=int(viol.sum()), below_margin=int(low.sum()),
            min_margin_rad=round(float(m[i]), 5), min_margin_frame=i, min_margin_pitch_roll=[round(float(x[i, 0]), 5), round(float(x[i, 1]), 5)],
            p5_margin_rad=round(float(np.percentile(m, 5)), 5), mean_margin_rad=round(float(m.mean()), 5),
            pitch_range=[round(float(x[:, 0].min()), 4), round(float(x[:, 0].max()), 4)],
            roll_range=[round(float(x[:, 1].min()), 4), round(float(x[:, 1].max()), 4)],
            max_abs_l1=round(float(np.abs(x).sum(1).max()), 4),
        )
    return out


def check_npz(spec: AnkleRegionSpec, npz: str | Path) -> dict:
    """Hard gate of a reference / rollout npz: every frame of both ankles inside the region with the safety margin."""
    with np.load(npz) as d:
        names = d["joint_names"].astype(str).tolist() if "joint_names" in d else None
        q = np.asarray(d["joint_pos"], float)
    if names is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_motion_f1 import F1_MJCF_ORDER
        names = list(F1_MJCF_ORDER)
    st = region_stats(spec, q, names)
    passed = all(v["below_margin"] == 0 for v in st.values())
    return dict(tool="f1_ankle_diamond/1", spec=spec.summary(), npz=str(npz), frames=int(len(q)), sides=st,
                gate="every frame margin >= safety_margin on both sides", **{"pass": passed})


def add_to_model_build(root: ET.Element, spec: AnkleRegionSpec | None):
    """Hook for tools that build the CPU model from the MJCF ElementTree (tools/f1_sim2sim.build_model)."""
    if spec is None:
        return
    for s in SIDES:
        spec.regions[s].add_to_etree(root, spec.joint_names[s])


def add_to_mjspec(spec_mj, spec: AnkleRegionSpec | None):
    """Hook for the training entity (src/partymimic/f1/f1_constants.get_spec) and the native replay."""
    if spec is None:
        return []
    names = []
    for s in SIDES:
        names += spec.regions[s].add_to_mjspec(spec_mj, spec.joint_names[s])
    return names


def write_mjcf(spec: AnkleRegionSpec, src: str | Path, dst: str | Path) -> str:
    tree = ET.parse(src)
    txt = ""
    for s in SIDES:
        txt += spec.regions[s].add_to_etree(tree.getroot(), spec.joint_names[s])
    ET.indent(tree, space="  ")
    tree.write(dst)
    return txt


def plot(spec: AnkleRegionSpec, npz: str | Path | None, out: str | Path, joint_names: list[str] | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    q = None
    if npz is not None:
        with np.load(npz) as d:
            q = np.asarray(d["joint_pos"], float)
            if "joint_names" in d:
                joint_names = d["joint_names"].astype(str).tolist()
    for ax, s in zip(axes, SIDES):
        reg = spec.regions[s]
        for a, ci, lab in [(reg.A, reg.c, "region (physics)"),
                           (reg.A, reg.c - spec.safety_margin, f"gate: region - {spec.safety_margin} rad")]:
            poly = _clip_polygon(np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float), a, ci)
            if len(poly) >= 3:
                ax.plot(np.r_[poly[:, 0], poly[:1, 0]], np.r_[poly[:, 1], poly[:1, 1]], "-", lw=2 if lab.startswith("region") else 1,
                        label=lab)
        sq = 0.523599
        ax.plot([-sq, sq, sq, -sq, -sq], [-sq, -sq, sq, sq, -sq], ":", color="gray", label="square +-0.5236 (old)")
        if q is not None:
            ip, ir = ankle_columns(joint_names, s)
            x = q[:, [ip, ir]]
            m = reg.margin(x)
            ax.plot(x[:, 0], x[:, 1], "-", color="tab:blue", lw=0.8, label="ankle path")
            bad = m < spec.safety_margin
            ax.plot(x[bad, 0], x[bad, 1], "r.", ms=3, label=f"below margin ({int(bad.sum())} frames)")
        ax.set_aspect("equal")
        ax.set_xlim(-0.7, 0.7)
        ax.set_ylim(-0.7, 0.7)
        ax.set_xlabel("ankle pitch [rad]")
        ax.set_ylabel("ankle roll [rad]")
        ax.set_title(f"{s} ankle: {reg.kind}")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{spec.name}  sha256 {spec.sha256[:12]}  margin {spec.safety_margin} rad")
    fig.tight_layout()
    fig.savefig(out, dpi=130)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True, help="ankle region JSON")
    ap.add_argument("--check-npz", default=None, help="motion npz to gate (reference or rollout)")
    ap.add_argument("--json", default=None, help="write the gate result here")
    ap.add_argument("--plot", default=None, help="png of the regions and the ankle path")
    ap.add_argument("--write-mjcf", nargs=2, metavar=("SRC", "DST"), default=None)
    ap.add_argument("--print-tendons", action="store_true")
    args = ap.parse_args()
    spec = AnkleRegionSpec.load(args.spec)
    print(json.dumps(spec.summary(), indent=1))
    if args.print_tendons:
        for s in SIDES:
            for t in spec.regions[s].tendons():
                print(s, json.dumps(t))
    rc = 0
    if args.check_npz:
        res = check_npz(spec, args.check_npz)
        print(json.dumps(res, indent=1))
        if args.json:
            Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json).write_text(json.dumps(res, indent=1) + "\n")
        if args.plot:
            plot(spec, args.check_npz, args.plot)
        rc = 0 if res["pass"] else 1
    if args.write_mjcf:
        txt = write_mjcf(spec, *args.write_mjcf)
        print(txt)
    sys.exit(rc)


if __name__ == "__main__":
    main()
