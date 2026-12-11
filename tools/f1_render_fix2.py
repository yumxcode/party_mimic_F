#!/usr/bin/env python3
"""Reference | policy-A | policy-B comparison video for the sim2real fix-#2 report (CPU, MuJoCo + OSMesa).

Top row: the reference motion and the rollouts of the given policies, rendered in the F1 visual model with one
fixed camera per clip (all robots in the same world frame, so a drift is seen as a drift).
Bottom left: top-down plot of the root paths (reference black, one colour per policy) and of the loaded feet
(centre of pressure of every loaded physics substep: a smear = the foot slid while it carried weight).
Bottom right: the metrics of tools/f1_sim2real_metrics.py (v2 JSON) of each policy.

Inputs are the --out_npz / --out_json files of tools/f1_sim2real_metrics.py v2 (deploy or baked mode).

usage (ucloud):
  MUJOCO_GL=osmesa python tools/f1_render_fix2.py --panels old=<old>.npz new=<new>.npz \
      --json old=<old>.json new=<new>.json --title "nominal" --out videos/x.mp4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from f1_render_compare import load_vis  # noqa: E402

COLORS = [(40, 90, 220), (215, 50, 45), (30, 150, 70), (200, 130, 20)]
LOAD_MIN_N = 5.0
PAD = 0.25  # margin around the trajectories in the top view (m)
AX_BOTTOM = 0.12  # the square axes of the top view: bottom fraction of the figure height


def parse_pairs(items: list[str]) -> list[tuple[str, str]]:
    out = []
    for it in items:
        k, v = it.split("=", 1)
        out.append((k, v))
    return out


def get_font(size: int):
    import matplotlib.font_manager as fm
    return ImageFont.truetype(fm.findfont("DejaVu Sans"), size)


def load(path: str) -> dict:
    d = np.load(path, allow_pickle=True)
    return {k: d[k] for k in d.files}


def axes_box(size: tuple[int, int]) -> tuple[float, float, float]:
    """(left px, bottom px, side px) of the square axes of the top view inside a figure of `size` px."""
    side = min(0.92 * size[0], 0.80 * size[1])
    return 0.5 * (size[0] - side), AX_BOTTOM * size[1], side


def to_px(lo: float, hi: float, size: tuple[int, int], x, y) -> tuple[float, float]:
    """World (x, y) -> figure pixels for data limits [lo - PAD, hi + PAD] on both axes."""
    left, bottom, side = axes_box(size)
    px = left + (np.asarray(x) - (lo - PAD)) / (hi - lo + 2 * PAD) * side
    py = bottom + ((hi + PAD) - np.asarray(y)) / (hi - lo + 2 * PAD) * side
    return px, py


def metric_lines(js: dict | None, label: str, color: tuple) -> list[tuple[str, tuple]]:
    if js is None:
        return [(label, color)]
    v2 = js.get("v2", {})
    dr = v2.get("drift_robot", {})
    sl = v2.get("slip", {})
    cf = v2.get("com_foot_robot", {})
    ss = js.get("per_phase", {}).get("single_support", {})
    nan = float("nan")
    slip = [sl.get(s, {}).get("slip_per_stance_cm_mean") for s in ("left", "right")]
    slip_txt = "-" if any(x is None for x in slip) else f"{slip[0]:.1f} / {slip[1]:.1f} cm"
    status = "completed" if js.get("success") else f"FELL at frame {js.get('fell_at')} of {js.get('frames_total')}"
    lines = [
        (label, color),
        (status, (20, 20, 20)),
        (f"joint err {js.get('joint_err_rad', nan):.4f} rad,  local body err {js.get('body_err_local_m', nan) * 1000:.1f} mm", (20, 20, 20)),
        (f"single-support ankle err {ss.get('ankle_err_ref_mean', nan):.4f} rad", (20, 20, 20)),
        (f"root drift vs reference at the end: fwd {dr.get('end_fwd_cm', nan):+.1f}, lat {dr.get('end_lat_cm', nan):+.1f} cm", (20, 20, 20)),
        (f"per-step drift |mean| {dr.get('per_step_drift_fwd_cm_absmean', nan):.2f} cm", (20, 20, 20)),
        (f"foot slip per stance L / R: {slip_txt}", (20, 20, 20)),
        (f"CoM on the stance foot: u = {cf.get('com_u_mean', nan):.2f} (0 heel, 1 toe), ahead of the toe {cf.get('com_ahead_of_toe_pct', nan):.0f} %", (20, 20, 20)),
    ]
    return lines


def topdown_background(ref: dict, panels: list[tuple[str, dict]], size: tuple[int, int], lo: float, hi: float) -> Image.Image:
    """Static top-down plot: root paths, loaded-foot centres of pressure (substeps), start / end markers."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dpi = 100
    fig = plt.figure(figsize=(size[0] / dpi, size[1] / dpi), dpi=dpi)
    left, bottom, side = axes_box(size)
    ax = fig.add_axes([left / size[0], bottom / size[1], side / size[0], side / size[1]])
    ax.set_xlim(lo - PAD, hi + PAD)
    ax.set_ylim(lo - PAD, hi + PAD)
    ax.set_aspect("equal")
    ax.grid(True, color=(0.85, 0.85, 0.85), lw=0.6)
    ax.set_xlabel("world x [m]", fontsize=8)
    ax.set_ylabel("world y [m]", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.plot(ref["ref_root_pos"][:, 0], ref["ref_root_pos"][:, 1], "-", color="black", lw=2.0, label="reference root")
    for i, (name, p) in enumerate(panels):
        c = tuple(v / 255 for v in COLORS[i % len(COLORS)])
        ax.plot(p["root_pos"][:, 0], p["root_pos"][:, 1], "-", color=c, lw=1.6, label=f"{name}: root")
        for s in ("left", "right"):
            fn = p.get(f"sub_fn_{s}")
            cop = p.get(f"sub_cop_{s}")
            if fn is None or cop is None:
                continue
            m = fn > LOAD_MIN_N
            if m.any():
                ax.plot(cop[m, 0], cop[m, 1], ".", color=c, ms=2.2, alpha=0.55)
    ax.plot(ref["ref_root_pos"][0, 0], ref["ref_root_pos"][0, 1], "o", color="black", ms=9, mfc="none", mew=2)
    for i, (name, p) in enumerate(panels):
        c = tuple(v / 255 for v in COLORS[i % len(COLORS)])
        ax.plot(p["root_pos"][0, 0], p["root_pos"][0, 1], "o", color=c, ms=9, mfc="none", mew=2)
        ax.plot(p["root_pos"][-1, 0], p["root_pos"][-1, 1], "x", color=c, ms=10, mew=3)
        ax.plot([], [], ".", color=c, ms=6, label=f"{name}: loaded foot, CoP per substep")
    ax.legend(fontsize=6.5, loc="upper right", framealpha=0.92)
    ax.set_title("top view: o = start, x = end; dots = centre of pressure while the foot is loaded (a smear = the foot slid)",
                 fontsize=7.5)
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return Image.fromarray(buf)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panels", nargs="+", required=True, help="label=rollout.npz (tools/f1_sim2real_metrics.py --out_npz)")
    ap.add_argument("--json", nargs="*", default=[], help="label=metrics.json of the same run")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mjcf_vis", default=None, help="default assets/f1/f1_party_vis.xml (vendor visual meshes)")
    ap.add_argument("--w", type=int, default=320)
    ap.add_argument("--h", type=int, default=320)
    ap.add_argument("--stride", type=int, default=2, help="keep every k-th 50 Hz frame")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--plot_h", type=int, default=300, help="minimum height of the top-down / metrics row")
    ap.add_argument("--text_w", type=int, default=460)
    ap.add_argument("--azimuth", type=float, default=150, help="camera azimuth (deg); 90 = looking from +y, 0 = from +x")
    ap.add_argument("--elevation", type=float, default=-12)
    args = ap.parse_args()
    REPO = Path(__file__).resolve().parent.parent
    mjcf_vis = Path(args.mjcf_vis) if args.mjcf_vis else REPO / "assets/f1/f1_party_vis.xml"

    pairs = parse_pairs(args.panels)
    js = dict(parse_pairs(args.json)) if args.json else {}
    panels = [(name, load(path)) for name, path in pairs]
    metrics = {name: (json.loads(Path(p).read_text()) if Path(p).exists() else None) for name, p in js.items()}
    ref = panels[0][1]  # the reference arrays are the same in every rollout npz
    n = min(len(p["q"]) for _, p in panels)
    T = len(ref["ref_q"])
    jnames = [str(x) for x in ref["joint_names"]]

    vis = load_vis(mjcf_vis, args.w, args.h)
    vdata = mujoco.MjData(vis)
    ren = mujoco.Renderer(vis, height=args.h, width=args.w)
    jid = [vis.joint(nm).id for nm in jnames]
    qadr = np.array([vis.jnt_qposadr[j] for j in jid])
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation = args.azimuth, args.elevation
    xs = np.concatenate([ref["ref_root_pos"][:n, 0]] + [p["root_pos"][:n, 0] for _, p in panels])
    ys = np.concatenate([ref["ref_root_pos"][:n, 1]] + [p["root_pos"][:n, 1] for _, p in panels])
    cam.lookat[:] = [0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()), 0.7]
    cam.distance = max(2.6, 1.6 * (max(xs.max() - xs.min(), ys.max() - ys.min()) + 0.7))
    lo, hi = min(xs.min(), ys.min()), max(xs.max(), ys.max())

    W = (len(panels) + 1) * args.w
    lines = []
    for i, (name, _) in enumerate(panels):
        lines += metric_lines(metrics.get(name), name, COLORS[i % len(COLORS)])
        lines.append(("", (0, 0, 0)))
    # title bar 30 + label bars 24 + the rendered row + the top-down / metrics row (tall enough for all metric lines)
    plot_h = max(args.plot_h, 14 + 17 * len(lines))
    H = 54 + args.h + plot_h
    plot_w = W - args.text_w
    f14, f12 = get_font(14), get_font(12)
    bg = topdown_background(ref, panels, (plot_w, plot_h), lo, hi)
    labels = ["reference"] + [name for name, _ in panels]

    def stamp(t: int) -> str:
        return f"t = {t / 50:.2f} s   frame {t}/{T}   (every {args.stride}th of the 50 Hz frames)"

    measure = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    title = args.title
    while measure.textlength(title, font=f14) + measure.textlength(stamp(0), font=f14) > W - 24 and len(title) > 8:
        title = title[:-2]  # keep the title left of the time stamp

    import imageio.v2 as imageio
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.out, fps=round(args.fps), codec="libx264", quality=8, macro_block_size=None)
    n_out = 0
    for t in range(0, min(T, n), args.stride):
        img = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(img)
        dr.rectangle([0, 0, W, 30], fill=(18, 18, 18))
        dr.text((8, 7), title, fill=(255, 255, 255), font=f14)
        st = stamp(t)
        dr.text((W - 8 - measure.textlength(st, font=f14), 7), st, fill=(200, 200, 200), font=f14)
        x = 0
        for i, lab in enumerate(labels):
            dr.rectangle([x, 30, x + args.w, 54], fill=(18, 18, 18))
            dr.text((x + 8, 34), lab, fill=(255, 255, 255) if i == 0 else COLORS[(i - 1) % len(COLORS)], font=f14)
            x += args.w
        x = 0
        mujoco.mj_resetData(vis, vdata)
        vdata.qpos[0:3], vdata.qpos[3:7], vdata.qpos[qadr] = ref["ref_p"][t, 0], ref["ref_root_quat"][t], ref["ref_q"][t]
        mujoco.mj_forward(vis, vdata)
        ren.update_scene(vdata, camera=cam)
        img.paste(Image.fromarray(ren.render()), (x, 54))  # below the label bar
        x += args.w
        for _, p in panels:
            mujoco.mj_resetData(vis, vdata)
            vdata.qpos[0:3], vdata.qpos[3:7], vdata.qpos[qadr] = p["body_pos"][t, 0], p["root_quat"][t], p["q"][t]
            mujoco.mj_forward(vis, vdata)
            ren.update_scene(vdata, camera=cam)
            img.paste(Image.fromarray(ren.render()), (x, 54))
            x += args.w
        y = args.h + 54
        frame_bg = bg.copy()
        d2 = ImageDraw.Draw(frame_bg)
        pts = [(ref["ref_root_pos"][t, 0], ref["ref_root_pos"][t, 1])] + [(p["root_pos"][t, 0], p["root_pos"][t, 1]) for _, p in panels]
        for i, (xx, yy) in enumerate(pts):
            c = "black" if i == 0 else COLORS[(i - 1) % len(COLORS)]
            px, py = to_px(lo, hi, (plot_w, plot_h), xx, yy)
            px, py = float(np.atleast_1d(px)[0]), float(np.atleast_1d(py)[0])
            d2.ellipse([px - 6, py - 6, px + 6, py + 6], outline=c, width=3)
        img.paste(frame_bg, (0, y))
        dr = ImageDraw.Draw(img)
        ty = y + 8
        for txt, col in lines:
            if txt:
                dr.text((plot_w + 10, ty), txt, fill=col, font=f12)
                ty += 17
            else:
                ty += 6
        writer.append_data(np.asarray(img))
        n_out += 1
    writer.close()
    size = Path(args.out).stat().st_size / 1e6
    print(f"wrote {args.out}: {n_out} frames, {size:.1f} MB, {W}x{H}")


if __name__ == "__main__":
    main()
