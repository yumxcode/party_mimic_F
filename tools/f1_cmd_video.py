#!/usr/bin/env python3
"""Command | reference | policy comparison video from a closed-loop rollout (tools/f1_closed_loop.py --out).

Top band: the command timeline of the moment (vx, vy, wz targets, active mode / clip, source) and scrolling
traces of commanded vs robot vs reference vx / vy / wz (0.5 s smoothed).
Left: the reference motion of the 50 Hz stream (what the tracker is given) played kinematically.
Right: what the frozen tracker did in CPU MuJoCo.
Both use the F1 visual MJCF (assets/f1/f1_party_vis.xml, vendor meshes via the assets/f1/meshes symlink).

Usage: python tools/f1_cmd_video.py --rollout eval/cmd/walk_speeds.npz --out videos/cmd_walk_speeds.mp4 [--fps 25 --w 480]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path(__file__).resolve().parent.parent
MODES = ("walk", "run", "stand")
FONT = ImageFont.load_default()


def load_vis(mjcf_vis: Path, w: int, h: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(mjcf_vis))
    spec.visual.global_.offwidth = max(int(spec.visual.global_.offwidth), w)
    spec.visual.global_.offheight = max(int(spec.visual.global_.offheight), h)
    wb = spec.worldbody
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.01], rgba=[0.55, 0.57, 0.6, 1.0], contype=0, conaffinity=0)
    dsl = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    wb.add_light(name="key", pos=[1.5, -2.0, 3.0], dir=[-0.4, 0.5, -0.8], diffuse=[0.9, 0.9, 0.9], specular=[0.2, 0.2, 0.2], type=dsl)
    wb.add_light(name="fill", pos=[-2.0, -1.0, 2.5], dir=[0.6, 0.3, -0.7], diffuse=[0.35, 0.35, 0.35], specular=[0.0, 0.0, 0.0], type=dsl)
    return spec.compile()


def trace(dr, x0, y0, w, h, series, t, win, ylim, title):
    """small scrolling plot: series = [(values, colour, label)], window = win frames"""
    dr.rectangle([x0, y0, x0 + w, y0 + h], outline=(90, 90, 90))
    a, b = max(0, t - win), t + 1
    for vals, col, _ in series:
        pts = []
        for i in range(a, b):
            x = x0 + (i - a) / max(win - 1, 1) * w
            y = y0 + h / 2 - float(np.clip(vals[min(i, len(vals) - 1)] / ylim, -1, 1)) * (h / 2 - 2)
            pts.append((x, y))
        if len(pts) > 1:
            dr.line(pts, fill=col, width=1)
    dr.line([(x0 + w - 2, y0), (x0 + w - 2, y0 + h)], fill=(255, 255, 255))
    dr.text((x0 + 3, y0 + 1), title, fill=(230, 230, 230), font=FONT)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--json", default=None, help="closed-loop json (segment / switch annotations)")
    ap.add_argument("--mjcf_vis", default=str(REPO / "assets/f1/f1_party_vis.xml"))
    ap.add_argument("--out", default="videos/cmd_compare.mp4")
    ap.add_argument("--fps", type=int, default=25, help="output fps (rollout is 50 Hz: stride = 50 / fps)")
    ap.add_argument("--w", type=int, default=480)
    ap.add_argument("--h", type=int, default=480)
    ap.add_argument("--band", type=int, default=150, help="command band height (px)")
    ap.add_argument("--quality", type=int, default=7)
    ap.add_argument("--max_mb", type=float, default=24.0)
    ap.add_argument("--dist", type=float, default=3.0)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    args = ap.parse_args()
    stride = max(1, 50 // args.fps)
    d = np.load(args.rollout, allow_pickle=True)
    meta = json.loads(Path(args.json).read_text()) if args.json else {}
    n = len(d["q"])
    f0 = int(args.start * 50)
    f1 = min(n, int(args.end * 50)) if args.end > 0 else n
    cmd_t, v_r, v_f, src = d["cmd_target"], d["v_robot"], d["v_ref"], d["src"]
    jid = [vis_id for vis_id in (None,)][:0]
    vis = load_vis(Path(args.mjcf_vis), args.w, args.h)
    vdata = mujoco.MjData(vis)
    ren = mujoco.Renderer(vis, height=args.h, width=args.w)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.azimuth, cam.elevation = args.dist, args.azimuth, args.elevation
    jnames = [str(x) for x in d["joint_names"]]
    jid = [vis.joint(nm).id for nm in jnames]
    qadr = np.array([vis.jnt_qposadr[j] for j in jid])
    W = 2 * args.w
    import imageio.v2 as imageio

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=args.fps, codec="libx264", quality=args.quality, macro_block_size=None)
    segs = meta.get("segments", [])
    switches = meta.get("switches", [])
    mode_of = np.array([("clip" if s == "clip" else "") for s in src])
    band = args.band
    win = 250  # 5 s of history in the traces
    out_n = 0
    for t in range(f0, f1, stride):
        img_band = Image.new("RGB", (W, band), (18, 18, 18))
        dr = ImageDraw.Draw(img_band)
        # left text block: time, segment, source, command
        seg = next((s for s in segs if s["f"][0] <= t < s["f"][1]), None)
        dr.text((8, 6), f"t = {t / 50:5.1f} s   segment: {seg['label'] if seg else '-'}   source: {src[t]}", fill=(255, 255, 255), font=FONT)
        c = cmd_t[t]
        if np.isfinite(c).all():
            dr.text((8, 20), f"cmd  vx {c[0]:+.2f}  vy {c[1]:+.2f}  wz {c[2]:+.2f}   (m/s, rad/s)", fill=(120, 220, 255), font=FONT)
        dr.text((8, 34), f"robot  vx {v_r[t, 0]:+.2f}  vy {v_r[t, 1]:+.2f}  wz {v_r[t, 2]:+.2f}", fill=(255, 210, 120), font=FONT)
        dr.text((8, 48), f"reference  vx {v_f[t, 0]:+.2f}  vy {v_f[t, 1]:+.2f}  wz {v_f[t, 2]:+.2f}", fill=(160, 230, 160), font=FONT)
        # switches: marker list
        sw = [s for s in switches if s["f"] <= t]
        if sw:
            last = sw[-1]
            dr.text((8, 62), f"last switch t={last['t']:.1f}s {last['event']} {last.get('clip') or ''} settle {last.get('settle_time_s')} s", fill=(255, 160, 160), font=FONT)
        if seg and seg.get("kind") == "gen" and "robot_err_mean" in seg:
            dr.text((8, 76), f"segment mean |err|: robot {np.round(seg['robot_err_mean'], 3).tolist()}  ref {np.round(seg['ref_err_mean'], 3).tolist()}", fill=(220, 220, 220), font=FONT)
        # traces on the right half of the band
        tw = (W - 300) // 3
        trace(dr, 300, 4, tw, band // 2 - 6, [(cmd_t[:, 0], (120, 220, 255), "cmd"), (v_r[:, 0], (255, 210, 120), "robot"), (v_f[:, 0], (160, 230, 160), "ref")], t, win, 2.5, "vx (m/s)")
        trace(dr, 300 + tw, 4, tw, band // 2 - 6, [(cmd_t[:, 1], (120, 220, 255), "cmd"), (v_r[:, 1], (255, 210, 120), "robot"), (v_f[:, 1], (160, 230, 160), "ref")], t, win, 1.0, "vy (m/s)")
        trace(dr, 300 + 2 * tw, 4, tw, band // 2 - 6, [(cmd_t[:, 2], (120, 220, 255), "cmd"), (v_r[:, 2], (255, 210, 120), "robot"), (v_f[:, 2], (160, 230, 160), "ref")], t, win, 1.5, "wz (rad/s)")
        # joint error trace
        trace(dr, 300, band // 2 + 2, W - 300 - 4, band // 2 - 8, [(d["joint_err_mean"], (255, 120, 120), "mean"), (d["joint_err"], (200, 80, 80), "max")], t, win, 0.6, "joint error |robot - reference| (rad): mean / max")
        # 3D panels
        rp, rq, rj = d["ref_rp"][t], d["ref_rq"][t], d["ref_q"][t]
        mujoco.mj_resetData(vis, vdata)
        vdata.qpos[0:3], vdata.qpos[3:7], vdata.qpos[qadr] = rp, rq, rj
        mujoco.mj_forward(vis, vdata)
        cam.lookat[:] = [rp[0], rp[1], 0.65]
        ren.update_scene(vdata, camera=cam)
        left = ren.render()
        mujoco.mj_resetData(vis, vdata)
        vdata.qpos[0:3], vdata.qpos[3:7], vdata.qpos[qadr] = d["root_pos"][t], d["root_quat"][t], d["q"][t]
        mujoco.mj_forward(vis, vdata)
        cam.lookat[:] = [d["root_pos"][t, 0], d["root_pos"][t, 1], 0.65]
        ren.update_scene(vdata, camera=cam)
        right = ren.render()
        im = Image.fromarray(np.concatenate((left, right), 1))
        d2 = ImageDraw.Draw(im)
        d2.rectangle([0, 0, args.w, 14], fill=(0, 0, 0))
        d2.rectangle([args.w, 0, W, 14], fill=(0, 0, 0))
        d2.text((6, 1), "reference (50 Hz stream: generator / mocap clip)", fill=(160, 230, 160), font=FONT)
        d2.text((args.w + 6, 1), "policy f1_all_e6b_s0 ckpt8000 (frozen) in MuJoCo", fill=(255, 210, 120), font=FONT)
        frame = Image.new("RGB", (W, band + args.h))
        frame.paste(img_band, (0, 0))
        frame.paste(im, (0, band))
        writer.append_data(np.asarray(frame))
        out_n += 1
        if out_n % 200 == 0:
            print(f"{out_n} frames, {out_n / args.fps:.0f} s", flush=True)
    writer.close()
    size = Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out}: {out_n} frames, {out_n / args.fps:.1f}s, {size:.1f} MB (limit {args.max_mb} MB)")
    if size > args.max_mb:
        print("WARNING: over the size limit; lower --quality / --w / --fps")


if __name__ == "__main__":
    main()
