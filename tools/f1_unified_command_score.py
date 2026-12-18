"""Metrics for the integrated CPU command suite; no simulator dependency."""
from __future__ import annotations

import numpy as np

import f1_unified_command_recipe as R
from f1_ref_stream import quat_to_mat, yaw_mat


def runs(mask, length):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in bounds.reshape(-1, 2) if b-a >= length]


def first_sustained(mask, length, latest):
    """Return onset, not confirmation; 10 samples represent a 0.2 s hold."""
    return next((a for a, _ in runs(mask, length) if a <= latest), None)


def smooth(x):
    x = np.pad(x, ((12, 12), (0, 0)), mode="edge")
    return np.stack([np.convolve(v, np.ones(25)/25, mode="valid") for v in x.T], axis=1)


def velocity(pos, quat, world_vel=None):
    mat = quat_to_mat(quat)
    yaw = np.unwrap(np.arctan2(mat[:, 1, 0], mat[:, 0, 0]))
    world_vel = np.gradient(pos, R.DT, axis=0) if world_vel is None else world_vel
    heading_vel = (world_vel[:, None, :] @ yaw_mat(mat))[:, 0, :2]
    return smooth(np.c_[heading_vel, np.gradient(yaw, R.DT)])


def derived(x):
    robot = velocity(x["root_pos"], x["root_quat"], x["qvel"][:, :3])
    ref = velocity(x["ref_root_pos"], x["ref_root_quat"])
    def local(p, root, quat):
        return (p-root[:, None]) @ yaw_mat(quat_to_mat(quat))
    body = local(x["body_pos"], x["root_pos"], x["root_quat"])
    body -= local(x["ref_p"], x["ref_root_pos"], x["ref_root_quat"])
    return dict(robot_vel=robot, ref_vel=ref, body_error=np.linalg.norm(body, axis=-1).mean(axis=1),
                joint_error=abs(x["q"].astype(float)-x["ref_q"]))


def pose(x, d, lo, hi, *, fell=False):
    s = slice(lo, hi)
    return dict(complete=True, success=not fell, fell_at=lo if fell else None,
                frames_played=hi-lo, frames_total=hi-lo,
                min_base_z=float(x["root_pos"][s, 2].min()), max_tilt_rad=float(x["tilt"][s].max()),
                body_err_local_m=float(d["body_error"][s].mean()), joint_err_rad=float(d["joint_error"][s].mean()))


def velocity_summary(d, sl, command=None):
    r, f = (d[k][sl] for k in ("robot_vel", "ref_vel"))
    out = dict(samples=len(r), robot_vel_mean=r.mean(0).tolist(), ref_vel_mean=f.mean(0).tolist(),
               ref_to_robot_mae=abs(r-f).mean(0).tolist())
    if command is not None:
        out.update(cmd_to_robot_mae=abs(r-command).mean(0).tolist(), cmd_to_ref_mae=abs(f-command).mean(0).tolist(),
                   cmd_to_ref_xy_mae=float(np.linalg.norm(f[:, :2]-command[:, :2], axis=1).mean()))
    return out


def gate(rows, group, item, value, limit, passed, *, hard=True):
    rows.append(dict(gate=group, item=item, value=value, limit=limit, passed=bool(passed), hard=hard))


def bound(rows, group, item, value, limit, *, hard=True):
    gate(rows, group, item, value, limit, value is not None and np.isfinite(value) and value <= limit, hard=hard)


def v1(rows, sim, x, d, spans, commands, skates):
    lim = R.LIMITS
    gate(rows, "V1", "continuous/no fall", sim["success"], True, sim["success"])
    bound(rows, "V1", "full max tilt rad", float(x["tilt"].max()), lim["tilt"])
    out = {}
    for span in spans:
        label, lo, hi = (span[k] for k in ("label", "lo", "hi"))
        # Only velocity drops the first second. The ramp has no steady portion.
        sl = slice(lo if label == "ramp" else lo+50, hi)
        m = velocity_summary(d, sl, commands[sl])
        out[label] = m
        bound(rows, "V1", label+" cmd→ref horizontal MAE m/s", m["cmd_to_ref_xy_mae"], lim["ref_speed"])
        m["reference_skate"] = skates[label]
        bound(rows, "V1", label+" reference support skate m/s", skates[label]["stance_speed_mean_m_s"], lim["ref_skate"])
        if "axis" in span:
            axis = span["axis"]
            bound(rows, "V1", label+" cmd→robot component MAE", m["cmd_to_robot_mae"][axis], span["limit"])
            if axis == 2:
                bound(rows, "V1", label+" cmd→ref yaw MAE rad/s", m["cmd_to_ref_mae"][2], lim["ref_speed"])
        if label == "stop":
            bound(rows, "V1", "stop horizontal speed m/s", float(np.linalg.norm(m["robot_vel_mean"][:2])), lim["stop"])
    bound(rows, "V1", "first three forward MAE mean m/s",
          float(np.mean([out[k]["cmd_to_robot_mae"][0] for k in ("vx_0.3", "vx_0.6", "vx_1.0")])), lim["forward_mean"])
    return out


def v2_walk(rows, span, d, *, requested_f=None):
    a, b, target, tol = (span[k] for k in ("lo", "hi", "vx", "tol"))
    cmd = np.tile([target, 0, 0], (b-a-50, 1))
    out = velocity_summary(d, slice(a+50, b), cmd)
    speed = out["robot_vel_mean"][0]
    key = span["label"]
    gate(rows, "V2", key+" robot steady vx m/s", speed, [target-tol, target+tol], target-tol <= speed <= target+tol)
    onset = first_sustained((d["robot_vel"][a:b, 0] >= target-tol) & (d["robot_vel"][a:b, 0] <= target+tol), 25, 100)
    latency = 0 if requested_f is None else a-requested_f
    out["entry_s"] = None if onset is None else (latency+onset)*R.DT
    if requested_f is not None:
        out.update(entry_from_effective_s=None if onset is None else onset*R.DT,
                   entry_f=None if onset is None else a+onset)
    bound(rows, "V2", key+" 0.5 s walk band entry, s", out["entry_s"], R.LIMITS["walk_enter_s"])
    return out


def switch_metrics(error, tilt, f, end, *, requested_f=None):
    if end-f < 50:
        raise ValueError("incomplete switch peak window")
    # First 1 s peak on [f, f+50). Allow an onset at exactly 1 s, but
    # never borrow confirmation frames from the following mode.
    onset = first_sustained(error[f:min(end, f+60)] <= R.LIMITS["settle_rad"], 10, 50)
    latency = 0 if requested_f is None else f-requested_f
    out = dict(settle_s=None if onset is None else (latency+onset)*R.DT,
               confirm_f=None if onset is None else f+onset+9,
               joint_peak_rad=float(error[f:f+50].max()), tilt_peak_rad=float(tilt[f:f+50].max()))
    if requested_f is not None:
        out.update(settle_from_effective_s=None if onset is None else onset*R.DT,
                   settle_f=None if onset is None else f+onset)
    return out


def v4(rows, switches):
    lim = R.LIMITS
    paths = [tuple(s["path"]) for s in switches]
    gate(rows, "V4", "six mandatory directed paths", paths, R.SWITCH_PATHS, paths == list(R.SWITCH_PATHS))
    fast = sum(s["settle_s"] is not None and s["settle_s"] <= lim["settle_fast_s"] for s in switches)
    frac = fast/len(switches) if switches else 0.0
    gate(rows, "V4", "fraction settling by 0.5 s", frac, {"min": lim["settle_fraction"]}, frac >= lim["settle_fraction"])
    for s in switches:
        key = "→".join(s["path"])
        bound(rows, "V4", key+" settle onset s", s["settle_s"], lim["settle_max_s"])
        bound(rows, "V4", key+" first-second joint peak rad", s["joint_peak_rad"], lim["switch_peak_rad"])
        bound(rows, "V4", key+" first-second tilt peak rad", s["tilt_peak_rad"], lim["tilt"])


def distribution(samples):
    x = np.asarray(samples, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("missing or malformed timing samples")
    return dict(n=len(x), mean=float(x.mean()), max=float(x.max()),
                **{f"p{p}": float(np.percentile(x, p)) for p in (50, 90, 95, 99)})


def v3(rows, label, sim, baseline, a_gates):
    baseline_ok = bool(baseline and baseline.get("success") is True and baseline.get("complete") is True
                       and baseline.get("frames_played") == R.DANCE_FRAMES
                       and all(baseline.get(k) is not None and np.isfinite(baseline[k]) for k in R.DANCE_DELTAS))
    gate(rows, "V3", label+" complete same-tracker from-reset baseline", baseline_ok, True, baseline_ok)
    for key, delta in R.DANCE_DELTAS.items():
        limit = baseline[key]+delta if baseline_ok else None
        gate(rows, "V3", label+" "+key, sim[key], limit, baseline_ok and np.isfinite(sim[key]) and sim[key] <= limit)
    for i in range(1, 6):
        name = f"A{i}"
        value = a_gates.get(name)
        gate(rows, "V3", label+" "+name, value, True, value is True)
