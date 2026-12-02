#!/usr/bin/env python3
"""Walk/run data recipe for UMR-retargeted F1 motions (PartyMimic npz in -> npz out).

Why: the nine gates were calibrated on the GMR dance line. UMR's retarget keeps the human
heel-strike / toe-off sole roll (stance flatness 46-75 %), maps the narrow human knee/ankle
positions onto F1's offset hips (both hip rolls ~7.5 deg "adducted" by the gate's sign test) and
pins elbows / wrists (gate 8). This stage applies the same *data-side* fixes the dance line used
(v6 = stance-sole flattening, GMR --stance_widen), without touching the gate thresholds:

  A. arms    : clamp elbow_pitch <= elbow_max, shoulder_roll <= shoulder_roll_max (keeps the arm off
               the body), low-pass the wrist joints (gate 4 velocity noise), clamp wrists.
  B. widen   : hip_roll left += delta, right -= delta (abduction), then re-reference the root height
               so the lowest sole corner stays where it was (GMR --stance_widen analogue).
  C. flatten : v6 recipe (tools/f1_flatten_feet.py) on 50 Hz npz: stance sole pitch > thr_p / roll >
               thr_r compressed by `factor`, ankle pitch/roll only, root lifted so nothing gets lower.
  D. lift    : root-only lift to --target_depth (tools/f1_build_library.py).

Everything else (hip pitch/yaw, knee, root xy / yaw, timing) is untouched. The nine gates are
re-run on the output by tools/f1_umr_batch_gates.py; nothing is relaxed.

Usage:
  python tools/f1_walkrun_recipe.py --npz work/umr_pm/accad_walking/B3_walk1_weichai_f1_29.npz \
      --out work/umr_pm_rec/accad_walking/B3_walk1_weichai_f1_29.npz --widen_deg 6
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import gaussian_filter1d

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import check_motion_f1 as C  # noqa: E402

MJCF = REPO / "assets/f1/f1_party.xml"
G = 9.81  # m/s^2, ballistic bridge of --plant_flight
MJ = C.F1_MJCF_ORDER  # legs -> lumbar -> arms (PartyMimic npz order)
J = {n: i for i, n in enumerate(MJ)}


class FK:
    def __init__(self, mjcf: Path = MJCF):
        self.m = mujoco.MjModel.from_xml_path(str(mjcf))
        self.d = mujoco.MjData(self.m)
        self.qadr = np.array([self.m.jnt_qposadr[self.m.joint(n).id] for n in MJ])
        self.lo = np.array([self.m.jnt_range[self.m.joint(n).id][0] for n in MJ])
        self.hi = np.array([self.m.jnt_range[self.m.joint(n).id][1] for n in MJ])
        self.bid = {s: self.m.body(C.B(f"{s}_ankle_roll_link")).id for s in ("left", "right")}
        self.hip = {s: self.m.body(f"{s}_hip_yaw").id for s in ("left", "right")}
        self.knee = {s: self.m.body(f"{s}_knee_pitch").id for s in ("left", "right")}
        self.base = self.m.body("base_link").id

    def fwd(self, pos, quat_wxyz, j):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[0:3] = pos
        self.d.qpos[3:7] = quat_wxyz
        self.d.qpos[self.qadr] = j
        mujoco.mj_forward(self.m, self.d)
        return self.d

    def soles(self, pos, quat_wxyz, j):
        d = self.fwd(pos, quat_wxyz, j)
        out = {}
        for s in ("left", "right"):
            Rm = d.xmat[self.bid[s]].reshape(3, 3)
            out[s] = np.array([d.xpos[self.bid[s]] + Rm @ np.array(c) for c in C.FOOT_CORNERS[s]])
        return out


def pr_angles(cz):
    heel, toe = cz[[0, 2]].mean(0), cz[[1, 3]].mean(0)
    medial, lateral = cz[[2, 3]].mean(0), cz[[0, 1]].mean(0)
    return (np.degrees(np.arctan2(heel[2] - toe[2], C.FOOT_LEN)),
            np.degrees(np.arctan2(medial[2] - lateral[2], C.FOOT_WID)))


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    k = np.ones(window) / window
    pad = window // 2
    xp = np.concatenate([x[:pad][::-1], x, x[-pad:][::-1]], axis=0)
    return np.stack([np.convolve(xp[:, c], k, mode="same")[pad:pad + len(x)] for c in range(x.shape[1])], 1)


def stance_runs(minz, contact_h, min_frames):
    contact = minz - C.FOOT_SPHERE_R < contact_h
    T = len(minz)
    stance = np.zeros(T, bool)
    i = 0
    while i < T:
        if contact[i]:
            j = i
            while j < T and contact[j]:
                j += 1
            if j - i >= min_frames:
                stance[i:j] = True
            i = j
        else:
            i += 1
    return stance


def flatness(soles, contact_h, min_frames, pitch_lim, roll_lim):
    out = {}
    for s in ("left", "right"):
        cz = soles[s]
        minz = cz[:, :, 2].min(1)
        st = stance_runs(minz, contact_h, min_frames)
        use = st if st.sum() >= 10 else (minz - C.FOOT_SPHERE_R < contact_h)
        p = np.degrees(np.arctan2(cz[:, [0, 2], 2].mean(1) - cz[:, [1, 3], 2].mean(1), C.FOOT_LEN))
        r = np.degrees(np.arctan2(cz[:, [2, 3], 2].mean(1) - cz[:, [0, 1], 2].mean(1), C.FOOT_WID))
        flat = (np.abs(p[use]) <= pitch_lim) & (np.abs(r[use]) <= roll_lim)
        out[s] = dict(flat_pct=float(flat.mean() * 100) if use.any() else 0.0, frames=int(use.sum()),
                      pitch_p95=float(np.percentile(np.abs(p[use]), 95)) if use.any() else 0.0,
                      roll_p95=float(np.percentile(np.abs(r[use]), 95)) if use.any() else 0.0)
    return out


def stance_metrics(fk, pos, quat, j, contact_h=0.03):
    """gate-9 quantities: double-support ankle gap / hip(-yaw) width, both hip rolls adducted."""
    T = len(j)
    gap = np.full(T, np.nan)
    both = np.zeros(T, bool)
    ds = np.zeros(T, bool)
    ank_lat = np.full((T, 2), np.nan)
    knee_lat = np.full((T, 2), np.nan)
    li, ri = J["left_hip_roll_joint"], J["right_hip_roll_joint"]
    thr = np.radians(3.0)
    for f in range(T):
        d = fk.fwd(pos[f], quat[f], j[f])
        hL, hR = d.xpos[fk.hip["left"]], d.xpos[fk.hip["right"]]
        aL, aR = d.xpos[fk.bid["left"]], d.xpos[fk.bid["right"]]
        kL, kR = d.xpos[fk.knee["left"]], d.xpos[fk.knee["right"]]
        hv = hL - hR
        lat = hv / np.linalg.norm(hv)
        gap[f] = np.dot(aL - aR, lat) / np.linalg.norm(hv)
        # lateral positions in the pelvis frame
        Rb = d.xmat[fk.base].reshape(3, 3)
        ank_lat[f] = [(Rb.T @ (aL - d.xpos[fk.base]))[1], (Rb.T @ (aR - d.xpos[fk.base]))[1]]
        knee_lat[f] = [(Rb.T @ (kL - d.xpos[fk.base]))[1], (Rb.T @ (kR - d.xpos[fk.base]))[1]]
        sl = min((d.xpos[fk.bid["left"]] + d.xmat[fk.bid["left"]].reshape(3, 3) @ np.array(c))[2] for c in C.FOOT_CORNERS["left"])
        sr = min((d.xpos[fk.bid["right"]] + d.xmat[fk.bid["right"]].reshape(3, 3) @ np.array(c))[2] for c in C.FOOT_CORNERS["right"])
        ds[f] = (sl - C.FOOT_SPHERE_R < contact_h) and (sr - C.FOOT_SPHERE_R < contact_h)
        both[f] = (j[f, li] < -thr) and (j[f, ri] > thr)
    dsr = gap[ds] if ds.sum() >= 10 else gap
    return dict(ds_frames=int(ds.sum()), ratio_mean=float(np.nanmean(dsr)), ratio_p5=float(np.nanpercentile(dsr, 5)),
                both_adduct_pct=float(both.mean() * 100),
                hiproll_L_mean_deg=float(np.degrees(j[:, J["left_hip_roll_joint"]].mean())),
                hiproll_R_mean_deg=float(np.degrees(j[:, J["right_hip_roll_joint"]].mean())),
                ankle_gap_ds_mean_m=float(np.abs(ank_lat[ds, 0] - ank_lat[ds, 1]).mean()) if ds.any() else None,
                knee_gap_ds_mean_m=float(np.abs(knee_lat[ds, 0] - knee_lat[ds, 1]).mean()) if ds.any() else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--widen_deg", type=float, default=6.0, help="hip-roll abduction offset (deg); 0 = off")
    ap.add_argument("--no_flatten", action="store_true")
    ap.add_argument("--pitch_thr_deg", type=float, default=4.0)
    ap.add_argument("--roll_thr_deg", type=float, default=3.0)
    ap.add_argument("--factor", type=float, default=0.2)
    ap.add_argument("--contact_h", type=float, default=0.03)
    ap.add_argument("--stance_min_frames", type=int, default=5, help="contact run length for stance (frames @50 Hz; same as the gate)")
    ap.add_argument("--ramp", type=int, default=3)
    ap.add_argument("--flatten_passes", type=int, default=2)
    ap.add_argument("--flatten_pad", type=int, default=3, help="frames of swing on each side of a stance run that are also flattened")
    ap.add_argument("--loaded_only", action="store_true",
                    help="flatten only the LOADED phase of each stance run (first 15 % / last 25 % of the run stay untouched, "
                         "short ramps), i.e. the same window door 7 measures in --gate7_mode loaded; implies --flatten_pad 0")
    ap.add_argument("--loaded_head_frac", type=float, default=0.15, help="--loaded_only: heel-strike fraction kept untouched at stance start (same as door 7)")
    ap.add_argument("--loaded_tail_frac", type=float, default=0.25, help="--loaded_only: roll-off fraction kept untouched at stance end (same as door 7)")
    ap.add_argument("--smooth", type=int, default=9)
    ap.add_argument("--max_corr", type=float, default=0.7)
    ap.add_argument("--elbow_max_deg", type=float, default=108.0)
    ap.add_argument("--shoulder_roll_max_deg", type=float, default=-8.0)
    ap.add_argument("--wrist_sigma_s", type=float, default=0.10)
    ap.add_argument("--arm_sigma_s", type=float, default=0.08, help="low-pass on shoulder/elbow (running arm-swing peaks exceed the F1 velocity limits)")
    ap.add_argument("--wrist_scale", type=float, default=0.8)
    ap.add_argument("--no_arms", action="store_true")
    ap.add_argument("--target_depth", type=float, default=-0.013)
    ap.add_argument("--no_lift", action="store_true")
    ap.add_argument("--lock", dest="lock", action="store_true", default=False, help="enable the stance foot-lock IK (off by default: the stance drift of the UMR data is ~2 cm, locking distorts the swing)")
    ap.add_argument("--lock_ramp", type=int, default=3, help="frames to ramp the lock in at stance start (50 Hz)")
    ap.add_argument("--lock_iters", type=int, default=6)
    ap.add_argument("--lock_damp", type=float, default=0.05, help="DLS damping (rad)")
    ap.add_argument("--lock_smooth", type=int, default=3)
    ap.add_argument("--lock_tol", type=float, default=0.0,
                    help="deadband for --lock: the IK only corrects sole-centre drift beyond this many metres (0 = lock exactly; "
                         "a few cm keeps a pivot/turn foot free while bounding the stance drift)")
    ap.add_argument("--no_plant", dest="plant", action="store_false", help="disable the per-frame root grounding")
    ap.add_argument("--plant_h", type=float, default=0.06, help="a foot within this height of the floor counts as near (m)")
    ap.add_argument("--plant_smooth", type=int, default=5)
    ap.add_argument("--plant_flight", choices=("hold", "bridge", "bridge_final"), default="hold",
                    help="root height through flight runs: hold = last grounded offset (v1..v7); bridge = ballistic parabola (a_z = -g) "
                         "between the planted root heights at take-off and landing (E1 single-variable change)")
    ap.add_argument("--bridge_max_frames", type=int, default=10, help="--plant_flight bridge: longest flight run bridged (frames @50 Hz)")
    ap.add_argument("--bridge_max_rise", type=float, default=0.08, help="--plant_flight bridge: largest apex rise accepted (m)")
    args = ap.parse_args()

    src = np.load(args.npz)
    fps = float(np.asarray(src["fps"]).reshape(-1)[0])
    names = [str(x) for x in src["joint_names"]]
    assert names == MJ, "expected MJCF order"
    j = src["joint_pos"].astype(np.float64).copy()
    pos = src["body_pos_w"][:, 0].astype(np.float64).copy()
    quat = src["body_quat_w"][:, 0].astype(np.float64).copy()
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    T = len(j)
    fk = FK()
    rep = {"src": str(args.npz), "frames": T, "fps": fps, "params": vars(args) | {"npz": str(args.npz), "out": str(args.out)}}

    def all_soles(p, q, jj):
        """{side: [T,4,3] world sole-corner positions}"""
        lst = [fk.soles(p[t], q[t], jj[t]) for t in range(T)]
        return {s: np.stack([lst[t][s] for t in range(T)]) for s in ("left", "right")}

    soles0 = all_soles(pos, quat, j)
    rep["before"] = {"flatness": flatness(soles0, args.contact_h, args.stance_min_frames, 10, 8),
                     "stance": stance_metrics(fk, pos, quat, j, args.contact_h)}
    minz_before = np.minimum(soles0["left"][:, :, 2].min(1), soles0["right"][:, :, 2].min(1))

    # ---- A. arms -------------------------------------------------------------
    if not args.no_arms:
        for s in ("left", "right"):
            j[:, J[f"{s}_elbow_pitch_joint"]] = np.minimum(j[:, J[f"{s}_elbow_pitch_joint"]], np.radians(args.elbow_max_deg))
            j[:, J[f"{s}_elbow_pitch_joint"]] = np.maximum(j[:, J[f"{s}_elbow_pitch_joint"]], 0.08)
            j[:, J[f"{s}_shoulder_roll_joint"]] = np.minimum(j[:, J[f"{s}_shoulder_roll_joint"]], np.radians(args.shoulder_roll_max_deg))
            j[:, J[f"{s}_shoulder_roll_joint"]] = np.maximum(j[:, J[f"{s}_shoulder_roll_joint"]], np.radians(-106.0))
            for aj in ("shoulder_pitch_joint", "shoulder_roll_joint", "shoulder_yaw_joint", "elbow_pitch_joint", "elbow_yaw_joint"):
                c = J[f"{s}_{aj}"]
                j[:, c] = gaussian_filter1d(j[:, c], args.arm_sigma_s * fps, mode="nearest")
            for w in ("wrist_pitch_joint", "wrist_roll_joint"):
                c = J[f"{s}_{w}"]
                # low-pass the retargeting noise, then scale (not clamp) into the usable band so a source
                # signal near the +-0.4 rad limit keeps its variation (gate 8 anti-pinning needs >= 2 % ROM)
                j[:, c] = gaussian_filter1d(j[:, c], args.wrist_sigma_s * fps, mode="nearest")
                j[:, c] = np.clip(args.wrist_scale * j[:, c], -0.37, 0.37)

    # ---- B. widen (hip-roll abduction) + re-reference root height ---------------
    widen_report = None
    if args.widen_deg > 0:
        d = np.radians(args.widen_deg)
        j[:, J["left_hip_roll_joint"]] += d
        j[:, J["right_hip_roll_joint"]] -= d
        soles_b = all_soles(pos, quat, j)
        minz_b = np.minimum(soles_b["left"][:, :, 2].min(1), soles_b["right"][:, :, 2].min(1))
        dz = minz_b - minz_before  # >0: the lowest sole rose -> lower the root by the same amount
        dz = smooth(dz[:, None], 5)[:, 0]
        pos[:, 2] -= dz
        widen_report = {"delta_deg": args.widen_deg, "root_z_shift_m": {"mean": float(-dz.mean()), "min": float(-dz.min()), "max": float(-dz.max())}}
    # ---- B2. plant: per-frame root grounding so the stance foot touches the floor ---------------
    # UMR's trajectory filter flattens the pelvis bob; with the leg angles fixed the stance sole then
    # hovers 1-4 cm at mid-stance and dips at double support. Lower the root per frame by the lowest
    # sole corner of any foot within --plant_h of the floor, smooth.
    # --plant_flight hold (v1..v7): frames with no near foot keep the last grounded offset. E0/E1 showed
    # that this and the 5-frame smoothing flatten the ballistic arcs of running (flight a_z -5 m/s^2
    # instead of -9.8, 23/104 arcs consistent), so the policy never leaves the ground.
    # --plant_flight bridge: only the flight runs (both soles above --contact_h for >= 2 frames) differ
    # from `hold`: their root height is replaced by a ballistic parabola (a_z = -g) between the planted
    # root heights at take-off and landing, so the reference flight is dynamically consistent. Stance
    # frames, the smoothing and every other step are identical to `hold`.
    ground_report = None
    if args.plant:
        soles_g = all_soles(pos, quat, j)
        low = np.minimum(soles_g["left"][:, :, 2].min(1), soles_g["right"][:, :, 2].min(1)) - C.FOOT_SPHERE_R
        near = low < args.plant_h
        dzg = np.zeros(T)
        last = 0.0
        for t in range(T):
            if near[t]:
                last = low[t]
            dzg[t] = last
        # fill the leading flight frames with the first grounded value
        first = int(np.argmax(near)) if near.any() else 0
        dzg[:first] = dzg[first] if first < T else 0.0
        dzg = smooth(dzg[:, None], args.plant_smooth)[:, 0]
        n_bridge = 0
        if args.plant_flight == "bridge":
            lowL = soles_g["left"][:, :, 2].min(1) - C.FOOT_SPHERE_R
            lowR = soles_g["right"][:, :, 2].min(1) - C.FOOT_SPHERE_R
            fl = (lowL > args.contact_h) & (lowR > args.contact_h)
            z_root = pos[:, 2] - dzg  # planted root height per frame (hold semantics)
            i = 0
            while i < T:
                if fl[i]:
                    k = i
                    while k < T and fl[k]:
                        k += 1
                    # only running flight phases are bridged (<= --bridge_max_frames); longer "flight"
                    # stretches (floating clip starts, hops) keep the hold semantics, as does a bridge whose
                    # apex rise would exceed --bridge_max_rise (an implausible take-off velocity)
                    if 2 <= k - i <= args.bridge_max_frames:
                        a, b = i, k
                        z0 = z_root[a - 1] if a >= 1 else z_root[a]
                        z1 = z_root[b] if b < T else z_root[b - 1]
                        tau = (b - a + 1) / fps
                        v0 = (z1 - z0 + 0.5 * G * tau ** 2) / tau
                        if v0 > 0 and v0 ** 2 / (2 * G) <= args.bridge_max_rise:
                            for f in range(a, b):
                                t = (f - (a - 1)) / fps
                                z_root[f] = z0 + v0 * t - 0.5 * G * t ** 2
                            n_bridge += 1
                    i = k
                else:
                    i += 1
            dzg = pos[:, 2] - z_root
        pos[:, 2] -= dzg
        ground_report = {"lowered_m": {"mean": float(dzg.mean()), "max": float(dzg.max()), "min": float(dzg.min())},
                         "near_frames_pct": float(near.mean() * 100), "flight_mode": args.plant_flight,
                         "bridged_flight_runs": n_bridge}
    j_lo, j_hi = fk.lo.copy(), fk.hi.copy()
    # keep everything inside the joint ranges after the offset
    for k, n in enumerate(MJ):
        j[:, k] = np.clip(j[:, k], j_lo[k] + 0.01, j_hi[k] - 0.01)

    # ---- B3. foot lock: damped-least-squares IK on the 6 leg joints so the stance sole centre keeps
    # its horizontal position (UMR's soft ground-contact cost leaves ~0.2 m/s of stance sliding, i.e.
    # the shuffle the user explicitly does not want). The lock weight ramps over --lock_ramp frames
    # at the start of each stance run; z and the sole orientation are left to the plant / flatten steps.
    lock_report = None
    if args.lock:
        def sole_centre_xy(d, s):
            Rm = d.xmat[fk.bid[s]].reshape(3, 3)
            c = np.mean([Rm @ np.array(k) for k in C.FOOT_CORNERS[s]], axis=0)
            return d.xpos[fk.bid[s]] + c
        leg = {s: [J[f"{s}_hip_pitch_joint"], J[f"{s}_hip_roll_joint"], J[f"{s}_hip_yaw_joint"],
                   J[f"{s}_knee_pitch_joint"], J[f"{s}_ankle_pitch_joint"], J[f"{s}_ankle_roll_joint"]] for s in ("left", "right")}
        dofadr = {s: np.array([fk.m.jnt_dofadr[fk.m.joint(MJ[k]).id] for k in leg[s]]) for s in ("left", "right")}
        jacp = np.zeros((3, fk.m.nv))
        soles_l = all_soles(pos, quat, j)
        def run_list(mask, min_len):
            out, i = [], 0
            while i < T:
                if mask[i]:
                    k = i
                    while k < T and mask[k]:
                        k += 1
                    if k - i >= min_len:
                        out.append((i, k))
                    i = k
                else:
                    i += 1
            return out
        stl = {s: run_list(soles_l[s][:, :, 2].min(1) - C.FOOT_SPHERE_R < args.contact_h, args.stance_min_frames) for s in ("left", "right")}
        lock_xy = {s: np.zeros((T, 2)) for s in ("left", "right")}
        wlock = {s: np.zeros(T) for s in ("left", "right")}
        for s in ("left", "right"):
            for a, b in stl[s]:
                d0 = fk.fwd(pos[a], quat[a], j[a])
                lock_xy[s][a:b] = sole_centre_xy(d0, s)[:2]
                r = max(1, min(args.lock_ramp, (b - a) // 3))
                wlock[s][a:b] = 1.0
                wlock[s][a:min(a + r, b)] = np.linspace(0.0, 1.0, r + 1)[1:]
        dq_lock = np.zeros((T, 6 * 2))
        for t in range(T):
            if wlock["left"][t] <= 0 and wlock["right"][t] <= 0:
                continue
            jt = j[t].copy()
            for s in ("left", "right"):
                if wlock[s][t] <= 0:
                    continue
                for it in range(args.lock_iters):
                    d = fk.fwd(pos[t], quat[t], jt)
                    p = sole_centre_xy(d, s)
                    e = wlock[s][t] * (lock_xy[s][t] - p[:2])
                    en = float(np.linalg.norm(e))
                    if en < 1e-4:
                        break
                    if args.lock_tol > 0:
                        # deadband: only the part of the drift beyond the tolerance is corrected (keeps pivots free)
                        if en <= args.lock_tol:
                            break
                        e = e * (1.0 - args.lock_tol / en)
                    mujoco.mj_jac(fk.m, d, jacp, None, p, fk.bid[s])
                    Jq = jacp[:2, dofadr[s]]  # 2 x 6
                    lam = args.lock_damp ** 2
                    dq = np.linalg.solve(Jq.T @ Jq + lam * np.eye(6), Jq.T @ e)  # DLS: minimise |J dq - e|^2 + lam|dq|^2
                    dq = np.clip(dq, -0.1, 0.1)
                    for k, c in enumerate(leg[s]):
                        jt[c] = np.clip(jt[c] + dq[k], j_lo[c] + 0.01, j_hi[c] - 0.01)
            dq_lock[t] = np.concatenate([jt[leg["left"]] - j[t, leg["left"]], jt[leg["right"]] - j[t, leg["right"]]])
        dq_lock = smooth(dq_lock, args.lock_smooth)
        for k, c in enumerate(leg["left"] + leg["right"]):
            j[:, c] = np.clip(j[:, c] + dq_lock[:, k], j_lo[c] + 0.01, j_hi[c] - 0.01)
        lock_report = {"leg_dq_max_abs_rad": [float(np.abs(dq_lock[:, k]).max()) for k in range(12)],
                       "leg_dq_mean_abs_rad_stance": [float(np.abs(dq_lock[dq_lock[:, k] != 0, k]).mean()) if (dq_lock[:, k] != 0).any() else 0.0 for k in range(12)]}

    # ---- C. v6 flattening (per-frame solve, ankle-only) ---------------------------
    # The sole pitch/roll depends on the whole leg pose, so the ankle-joint gain is measured
    # *per frame* (central difference, 2x2 system) and solved iteratively (3 passes); a gain
    # measured once at frame 0 flips sign in running poses and saturates the ankle.
    flat_report = None
    if not args.no_flatten:
        thr_p, thr_r, fac = args.pitch_thr_deg, args.roll_thr_deg, args.factor

        def compress(a, thr):
            return np.sign(a) * np.where(np.abs(a) > thr, thr + fac * (np.abs(a) - thr), np.abs(a))

        st = {}
        for s in ("left", "right"):
            mz = soles_b[s][:, :, 2].min(1) if args.widen_deg > 0 else soles0[s][:, :, 2].min(1)
            st[s] = stance_runs(mz, args.contact_h, args.stance_min_frames)
        w = {}
        for s in ("left", "right"):
            # stance weight: 1 over each stance run, padded by --flatten_pad frames on both sides (the gate's
            # 3 cm contact band at 50 Hz catches the first/last swing frames of a run, where the foot is
            # still pitched; flattening them keeps the sole flat until it is clear of the band), with a
            # short ramp at the padded edges so short running stances still reach 1.
            ws = np.zeros(T)
            i = 0
            while i < T:
                if st[s][i]:
                    k = i
                    while k < T and st[s][i]:
                        k += 1
                    if args.loaded_only:
                        # loaded phase only (door 7 --gate7_mode loaded): the heel-strike / toe-off roll at the
                        # run edges is kept as retargeted; weight ramps over min(ramp, 10 %) frames
                        n = k - i
                        lo, hi = i + int(round(args.loaded_head_frac * n)), k - int(round(args.loaded_tail_frac * n))
                        if hi > lo:
                            r = max(1, min(args.ramp, n // 10))
                            seg = np.ones(hi - lo)
                            seg[:r] = np.linspace(0, 1, r + 1)[1:]
                            seg[-r:] = np.linspace(1, 0, r + 1)[1:]
                            ws[lo:hi] = np.maximum(ws[lo:hi], seg)
                        i = k
                        continue
                    a0, b0 = max(0, i - args.flatten_pad), min(T, k + args.flatten_pad)
                    r = max(1, min(args.ramp, (b0 - a0) // 3))
                    seg = np.ones(b0 - a0)
                    seg[:r] = np.linspace(0, 1, r + 1)[1:]
                    seg[-r:] = np.linspace(1, 0, r + 1)[1:]
                    ws[a0:b0] = np.maximum(ws[a0:b0], seg)
                    i = k
                else:
                    i += 1
            w[s] = smooth(ws[:, None], 3)[:, 0]
        jp_ = {"left": J["left_ankle_pitch_joint"], "right": J["right_ankle_pitch_joint"]}
        jr_ = {"left": J["left_ankle_roll_joint"], "right": J["right_ankle_roll_joint"]}
        base = j.copy()
        minz_c0 = np.array([min(fk.soles(pos[t], quat[t], j[t])[s][:, 2].min() for s in ("left", "right")) for t in range(T)])
        corr = np.zeros((T, 4))  # L pitch, L roll, R pitch, R roll
        eps = 0.01
        for t in range(T):
            if w["left"][t] <= 0 and w["right"][t] <= 0:
                continue
            jt = j[t].copy()
            for s in ("left", "right"):
                if w[s][t] <= 0:
                    continue
                k = 0 if s == "left" else 2
                for _ in range(3):
                    p0, r0 = pr_angles(fk.soles(pos[t], quat[t], jt)[s])
                    tp = p0 + w[s][t] * (compress(p0, thr_p) - p0)
                    tr = r0 + w[s][t] * (compress(r0, thr_r) - r0)
                    if abs(tp - p0) < 0.05 and abs(tr - r0) < 0.05:
                        break
                    # local 2x2 gain [pitch, roll] per [ankle pitch, ankle roll]
                    G2 = np.zeros((2, 2))
                    for col, jn in enumerate((jp_[s], jr_[s])):
                        jq = jt.copy(); jq[jn] += eps
                        pq, rq = pr_angles(fk.soles(pos[t], quat[t], jq)[s])
                        jq = jt.copy(); jq[jn] -= eps
                        pm, rm = pr_angles(fk.soles(pos[t], quat[t], jq)[s])
                        G2[0, col] = (pq - pm) / (2 * eps)
                        G2[1, col] = (rq - rm) / (2 * eps)
                    try:
                        dq = np.linalg.solve(G2, np.array([tp - p0, tr - r0]))
                    except np.linalg.LinAlgError:
                        dq = np.array([(tp - p0) / G2[0, 0], (tr - r0) / G2[1, 1]])
                    dq = np.clip(dq, -0.25, 0.25)
                    jt[jp_[s]] = np.clip(jt[jp_[s]] + dq[0], max(j_lo[jp_[s]] + 0.01, base[t, jp_[s]] - args.max_corr),
                                         min(j_hi[jp_[s]] - 0.01, base[t, jp_[s]] + args.max_corr))
                    jt[jr_[s]] = np.clip(jt[jr_[s]] + dq[1], max(j_lo[jr_[s]] + 0.01, base[t, jr_[s]] - args.max_corr),
                                         min(j_hi[jr_[s]] - 0.01, base[t, jr_[s]] + args.max_corr))
            corr[t] = [jt[jp_["left"]] - base[t, jp_["left"]], jt[jr_["left"]] - base[t, jr_["left"]],
                       jt[jp_["right"]] - base[t, jp_["right"]], jt[jr_["right"]] - base[t, jr_["right"]]]
        # temporal smoothing of the corrections (keeps the gait, removes frame-to-frame jitter); the moving
        # average halves short pulses (a 10-frame heel-strike in a run), so a second pass re-solves the
        # residual on the smoothed pose and adds it with a shorter window.
        corr_s = smooth(corr, args.smooth)
        for k, c in enumerate((jp_["left"], jr_["left"], jp_["right"], jr_["right"])):
            j[:, c] = np.clip(base[:, c] + corr_s[:, k], j_lo[c] + 0.01, j_hi[c] - 0.01)
        if args.flatten_passes >= 2:
            corr2 = np.zeros((T, 4))
            for t in range(T):
                if w["left"][t] <= 0 and w["right"][t] <= 0:
                    continue
                jt = j[t].copy()
                for s_ in ("left", "right"):
                    if w[s_][t] <= 0:
                        continue
                    for _ in range(3):
                        p0, r0 = pr_angles(fk.soles(pos[t], quat[t], jt)[s_])
                        tp = p0 + w[s_][t] * (compress(p0, thr_p) - p0)
                        tr = r0 + w[s_][t] * (compress(r0, thr_r) - r0)
                        if abs(tp - p0) < 0.05 and abs(tr - r0) < 0.05:
                            break
                        G2 = np.zeros((2, 2))
                        for col, jn in enumerate((jp_[s_], jr_[s_])):
                            jq = jt.copy(); jq[jn] += eps
                            pq, rq = pr_angles(fk.soles(pos[t], quat[t], jq)[s_])
                            jq = jt.copy(); jq[jn] -= eps
                            pm, rm = pr_angles(fk.soles(pos[t], quat[t], jq)[s_])
                            G2[0, col] = (pq - pm) / (2 * eps)
                            G2[1, col] = (rq - rm) / (2 * eps)
                        try:
                            dq = np.linalg.solve(G2, np.array([tp - p0, tr - r0]))
                        except np.linalg.LinAlgError:
                            dq = np.array([(tp - p0) / G2[0, 0], (tr - r0) / G2[1, 1]])
                        dq = np.clip(dq, -0.25, 0.25)
                        jt[jp_[s_]] = np.clip(jt[jp_[s_]] + dq[0], max(j_lo[jp_[s_]] + 0.01, base[t, jp_[s_]] - args.max_corr),
                                             min(j_hi[jp_[s_]] - 0.01, base[t, jp_[s_]] + args.max_corr))
                        jt[jr_[s_]] = np.clip(jt[jr_[s_]] + dq[1], max(j_lo[jr_[s_]] + 0.01, base[t, jr_[s_]] - args.max_corr),
                                             min(j_hi[jr_[s_]] - 0.01, base[t, jr_[s_]] + args.max_corr))
                corr2[t] = [jt[jp_["left"]] - j[t, jp_["left"]], jt[jr_["left"]] - j[t, jr_["left"]],
                            jt[jp_["right"]] - j[t, jp_["right"]], jt[jr_["right"]] - j[t, jr_["right"]]]
            corr2 = smooth(corr2, 5)
            for k, c in enumerate((jp_["left"], jr_["left"], jp_["right"], jr_["right"])):
                j[:, c] = np.clip(j[:, c] + corr2[:, k], np.maximum(j_lo[c] + 0.01, base[:, c] - args.max_corr),
                                  np.minimum(j_hi[c] - 0.01, base[:, c] + args.max_corr))
                corr[:, k] = j[:, c] - base[:, c]
        dz = np.zeros(T)
        for t in range(T):
            cz = fk.soles(pos[t], quat[t], j[t])
            dz[t] = max(minz_c0[t] - min(cz["left"][:, 2].min(), cz["right"][:, 2].min()), 0.0)
        dz = np.maximum(smooth(dz[:, None], args.smooth)[:, 0], dz)
        pos[:, 2] += dz
        flat_report = {"ankle_corr_max_abs_rad": [float(np.abs(corr[:, k]).max()) for k in range(4)],
                       "ankle_corr_mean_abs_rad": [float(np.abs(corr[:, k]).mean()) for k in range(4)],
                       "root_lift_m": {"mean": float(dz.mean()), "max": float(dz.max())}}

    # ---- D. final root-only lift ------------------------------------------------
    lift_report = None
    if not args.no_lift:
        zs = np.array([min(fk.soles(pos[t], quat[t], j[t])[s][:, 2].min() for s in ("left", "right")) - C.FOOT_SPHERE_R for t in range(T)])
        z0 = zs.copy()
        total = np.zeros(T)
        for _ in range(8):
            need = np.maximum(0.0, -(zs - args.target_depth))
            if need.max() <= 0:
                break
            bump = gaussian_filter1d(need, 3.0, mode="nearest")
            total += bump
            pos[:, 2] += bump
            zs = np.array([min(fk.soles(pos[t], quat[t], j[t])[s][:, 2].min() for s in ("left", "right")) - C.FOOT_SPHERE_R for t in range(T)])
        res = np.maximum(0.0, -(zs - args.target_depth))
        if res.max() > 0:
            pos[:, 2] += res
            total += res
        lift_report = {"frames_penetrating": int((z0 < args.target_depth).sum()), "max_penetration_m": float(min(0.0, z0.min())),
                       "max_lift_m": float(total.max()), "mean_lift_m": float(total.mean())}

    # ---- E. --plant_flight bridge_final: ballistic root arc on the FINAL pose's flight runs -----------
    # Same single variable as `bridge` (root height through flight), but detected on the final sole heights
    # (after flatten + lift) so the bridged frames coincide with the flight runs any consumer will detect,
    # and without the 10-frame cap: every flight run grounded on both sides is bridged unless its parabola
    # would need an apex rise above --bridge_max_rise (hops / floating stretches keep the hold semantics).
    bridge_report = None
    if args.plant and args.plant_flight == "bridge_final":
        # sole heights on the current pose (plant hold + flatten + lift applied)
        soles_f = all_soles(pos, quat, j)
        lowL = soles_f["left"][:, :, 2].min(1) - C.FOOT_SPHERE_R
        lowR = soles_f["right"][:, :, 2].min(1) - C.FOOT_SPHERE_R
        fl = (lowL > args.contact_h) & (lowR > args.contact_h)
        n_b = n_skip = 0
        i = 0
        while i < T:
            if fl[i]:
                k = i
                while k < T and fl[k]:
                    k += 1
                a, b = i, k
                if b - a >= 2 and a >= 1 and b < T:
                    z0, z1 = pos[a - 1, 2], pos[b, 2]
                    tau = (b - a + 1) / fps
                    v0 = (z1 - z0 + 0.5 * G * tau ** 2) / tau
                    if v0 > 0 and v0 ** 2 / (2 * G) <= args.bridge_max_rise:
                        for f in range(a, b):
                            t = (f - (a - 1)) / fps
                            pos[f, 2] = z0 + v0 * t - 0.5 * G * t ** 2
                        n_b += 1
                    else:
                        n_skip += 1
                else:
                    n_skip += 1
                i = k
            else:
                i += 1
        bridge_report = {"bridged_flight_runs": n_b, "skipped_flight_runs": n_skip}

    # ---- write --------------------------------------------------------------------
    bp = np.zeros((T, 1, 3), np.float32)
    bq = np.zeros((T, 1, 4), np.float32)
    for t in range(T):
        d = fk.fwd(pos[t], quat[t], j[t])
        bp[t, 0] = d.xpos[fk.base]
        bq[t, 0] = d.xquat[fk.base]
    soles1 = all_soles(bp[:, 0], bq[:, 0], j)
    rep["after"] = {"flatness": flatness(soles1, args.contact_h, args.stance_min_frames, 10, 8),
                    "stance": stance_metrics(fk, bp[:, 0], bq[:, 0], j, args.contact_h)}
    v = np.linalg.norm(np.diff(bp[:, 0, :2], axis=0), axis=1) * fps
    rep["speed_mps"] = {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)), "max": float(v.max())}
    rep["widen"], rep["flatten"], rep["lift"], rep["plant"], rep["lock"] = widen_report, flat_report, lift_report, ground_report, lock_report
    rep["bridge_final"] = bridge_report
    lim_viol = int(((j < j_lo - 1e-6) | (j > j_hi + 1e-6)).any(1).sum())
    rep["joint_limit_violation_frames"] = lim_viol
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, fps=np.float32(fps), joint_pos=j.astype(np.float32), body_pos_w=bp, body_quat_w=bq,
             joint_names=np.array(MJ), source=src["source"] if "source" in src.files else args.npz.name)
    Path(str(args.out) + ".json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str))
    b, a = rep["before"], rep["after"]
    print(f"[recipe] {args.npz.name}: flat L/R {b['flatness']['left']['flat_pct']:.0f}/{b['flatness']['right']['flat_pct']:.0f} -> "
          f"{a['flatness']['left']['flat_pct']:.0f}/{a['flatness']['right']['flat_pct']:.0f} | hiproll L/R {b['stance']['hiproll_L_mean_deg']:+.1f}/{b['stance']['hiproll_R_mean_deg']:+.1f} -> "
          f"{a['stance']['hiproll_L_mean_deg']:+.1f}/{a['stance']['hiproll_R_mean_deg']:+.1f} both-adduct {b['stance']['both_adduct_pct']:.1f}% -> {a['stance']['both_adduct_pct']:.1f}% | "
          f"ds ratio {b['stance']['ratio_mean']:.2f}/{b['stance']['ratio_p5']:.2f} -> {a['stance']['ratio_mean']:.2f}/{a['stance']['ratio_p5']:.2f} | ankle gap DS {a['stance']['ankle_gap_ds_mean_m']} | lim {lim_viol}")


if __name__ == "__main__":
    main()
