"""F1 review: .venv311/bin/python v3/render.py ID [--fps 25] [--check-only]

No policy replay. Fixed clips have no scalar command: show reference XY
speed instead. Session uses signed world X velocity. Both use 0.5 s trailing
windows (shortened at startup). Limit indicators include every 200 Hz sample.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import imageio_ffmpeg as ff
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE.parent / 'tools'))
from f1_render_compare import load_vis

W, H, VIEW = 1280, 720, 896
CYAN, WHITE, MUTED, RED, GREEN = '#51dcef', '#f4f8ff', '#a4b6cf', '#ff756c', '#64e3ad'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prepare(folder, row, model, fps):
    name, sim = row['id'], row['sim']
    path = folder / name / 'trace.npz'
    require(hashlib.sha256(path.read_bytes()).hexdigest() == row['trace_sha'], path)
    with np.load(path) as x:
        pose = x['qpos']
        n = len(pose)
        require(n == sim['frames_total'] == sim['frames_played'] and sim['complete'], name)
        require(pose.shape == (n, model.nq) and np.isfinite(pose).all(), name)
        np.testing.assert_allclose(x['time'], np.arange(n)/50, atol=1e-6)
        state = np.vstack([pose[0], x['sub_state']])
        np.testing.assert_allclose(state[::4], pose, atol=1e-9)
        ids = [model.joint(str(j)).id for j in x['joint_names']]
        q = state[:, model.jnt_qposadr[ids]]
        lo, hi = model.jnt_range[ids].T
        ankle = np.vstack([x['ankle_margin'][0], x['sub_ankle_margin']])
        violations = np.column_stack([((q < lo) | (q > hi)).any(1), (ankle < 0).any(1)])
        for k, key in enumerate(('ordinary', 'diamond')):
            require(violations[:, k].sum() == sim[key]['count'], f'{name}: {key} mismatch')
        ref, tilt = x['ref_root_pos'], x['tilt']
    integrated = name == 'session'
    modes = []
    if integrated:
        source = folder / 'session.npz'
        require(hashlib.sha256(source.read_bytes()).hexdigest() == row['ref_sha'], source)
        with np.load(source) as z:
            cmd = z['command']
        for s in json.loads((folder/'schedule.json').read_text()):
            require(s['lo'] == len(modes) < s['hi'], 'invalid schedule')
            modes.extend([s['mode']] * (s['hi'] - s['lo']))
        require(len(modes) == len(cmd) == n, 'session length mismatch')
    else:
        modes = [Path(row['reference']).stem.split('_')[0]] * n
    i = np.arange(n)
    start = np.maximum(i-25, 0)

    def speed(p):
        v = (p[:, :2] - p[start, :2]) * (50 / np.maximum(i-start, 1))[:, None]
        return v[:, 0] if integrated else np.linalg.norm(v, axis=1)

    step = 50 // fps
    # Group substeps by displayed interval ending at each sampled pose.
    # Include any final unpaired 50 Hz sample in the last frame at 25 fps.
    samples = i[::step]
    cuts = np.r_[0, 4*samples[:-1]+1]
    hits = np.add.reduceat(violations, cuts, axis=0)
    return SimpleNamespace(row=row, pose=pose, tilt=tilt, modes=modes, samples=samples,
                           cmd=cmd if integrated else speed(ref), measured=speed(pose),
                           hits=hits, totals=hits.cumsum(0), integrated=integrated)


def grid(scene, xy):
    # Recenter the finite patch only on integer world coordinates.
    for axis in (0, 1):
        for j in range(-20, 21):
            p = np.array([*np.floor(xy), .002])
            p[axis] += j * .5
            delta = np.zeros(3)
            delta[1-axis] = 10
            g = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            color = [.24, .31, .39, 1] if j % 2 == 0 else [.43, .48, .54, 1]
            if p[axis] == 0:
                color = [.1, .55, .54, 1] if axis == 0 else [.86, .38, .25, 1]
            line = mj.mjtGeom.mjGEOM_LINE
            mj.mjv_initGeom(g, line, np.zeros(3), np.zeros(3), np.eye(3).ravel(), np.array(color, np.float32))
            mj.mjv_connector(g, line, 1 if j % 2 else 2, p-delta, p+delta)


def overlay(rgb, candidate, clip, k, fonts):
    frame = Image.new('RGB', (W, H), '#101c2e')
    frame.paste(Image.fromarray(rgb), (0, 0))
    draw = ImageDraw.Draw(frame)
    i = clip.samples[k]
    row = clip.row
    n = len(clip.pose)
    end = clip.samples[k+1]-1 if k+1 < len(clip.samples) else n-1

    def text(y, label, size=21, color=WHITE):
        while size > 12 and fonts[size].getlength(label) > W-VIEW-44:
            size -= 1
        draw.text((VIEW+22, y), label, font=fonts[size], fill=color, anchor='lt')

    text(26, f'F1    /    {candidate}    /    {row["group"].upper()}', 20, CYAN)
    text(59, row['id'], 19, MUTED)
    text(103, clip.modes[i].upper(), 36)
    text(155, f'{i/50:06.2f}  /  {n/50:.2f} s', 27)
    draw.rectangle((VIEW+22, 198, W-22, 202), '#34445e')
    draw.rectangle((VIEW+22, 198, VIEW+22+(W-VIEW-44)*(k+1)/len(clip.samples), 202), CYAN)
    text(227, ('WORLD X' if clip.integrated else 'PLANAR XY')+'   /   m/s   /   0.5 s', 17, MUTED)
    label = 'CMD' if clip.integrated else 'REF'
    value = f'{clip.cmd[i]:+.2f}' if i or clip.integrated else '--'
    text(262, f'{label}     {value}', 28, CYAN)
    actual = f'{clip.measured[i]:+.2f}' if i else '--'
    text(303, f'MEAS   {actual}', 28)
    x, y, z = clip.pose[i, :3]
    text(355, f'XY   {x:+.2f}   {y:+.2f} m', 20)
    text(387, f'Z   {z:.2f} m     Tilt   {clip.tilt[i]:.2f} rad', 20)
    text(438, 'LIMITS    /    200 Hz hits so far', 18, MUTED)
    for a, title in enumerate(('Joint', 'Ankle diamond')):
        count = clip.totals[k, a]
        status = 'OVER' if clip.hits[k, a] else 'clear'
        text(471+34*a, f'{title}   {status}  /  {count}', 21, RED if clip.hits[k, a] else WHITE)
    fall = row['sim']['fell_at']
    fallen = fall is not None and end >= fall
    text(556, f'FALL  @  {fall/50:.2f} s' if fallen else 'No fall yet', 24, RED if fallen else GREEN)
    failed = [key for key, ok in row['gates'].items() if not ok]
    text(600, f'FINAL   FAIL   /   {len(failed)} gates' if failed else 'FINAL   PASS', 23, RED if failed else GREEN)
    text(635, 'First: '+failed[0] if failed else 'All gates passed', 17, MUTED)
    text(682, 'World grid    0.5 m   /   bold 1 m', 18, CYAN)
    return frame.tobytes()


def encode(path, fps, frames, expected):
    tmp = path.with_suffix('.partial.mp4')
    exe = ff.get_ffmpeg_exe()
    try:
        args = [exe, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                '-r', str(fps), '-i', '-', '-an', '-c:v', 'libx264', '-crf', '17', '-preset', 'fast',
                '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(tmp)]
        with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
            with proc.stdin:
                for buf in frames:
                    proc.stdin.write(buf)
        require(proc.returncode == 0, f'encode failed: {path}')
        progress = subprocess.check_output([exe, '-v', 'error', '-xerror', '-progress', 'pipe:1',
            '-i', str(tmp), '-map', '0:v:0', '-fps_mode', 'passthrough', '-f', 'null', '-'], text=True)
        fields = dict(line.split('=', 1) for line in progress.splitlines() if '=' in line)
        decoded = int(fields['frame'])
        require(decoded == expected, f'{path}: decoded {decoded}, expected {expected}')
        tmp.replace(path)
        return decoded
    finally:
        tmp.unlink(missing_ok=True)


def frames(renderer, model, candidate, clip, fonts):
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.azimuth, cam.elevation, cam.distance = 123, -14, 3.25
    opt = mj.MjvOption()
    opt.geomgroup[3:] = 0
    for k, i in enumerate(clip.samples):
        data.qpos[:] = clip.pose[i]
        mj.mj_forward(model, data)
        cam.lookat[:2] = clip.pose[max(0,i-6):i+7, :2].mean(0)
        cam.lookat[2] = .77
        renderer.update_scene(data, camera=cam, scene_option=opt)
        grid(renderer.scene, cam.lookat[:2])
        yield overlay(renderer.render(), candidate, clip, k, fonts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('id')
    parser.add_argument('--fps', type=int, choices=(25, 50), default=50)
    parser.add_argument('--check-only', action='store_true', help='validate inputs without opening GL or writing videos')
    args = parser.parse_args()
    folder = BASE/'eval'/args.id
    require(folder.resolve().parent == (BASE/'eval').resolve(), 'invalid candidate')
    rows = json.loads((folder/'summary.json').read_text())['rows']
    names = {r['id'] for r in rows}
    require(len(names) == len(rows) == 12 and {'session', 'm16'} <= names and
            names == {p.parent.name for p in folder.glob('*/trace.npz')}, 'incomplete suite')
    model = load_vis(BASE.parent/'assets/f1/f1_party_vis.xml', VIEW, H)
    require(model.nmesh > 0, 'missing F1 meshes')
    model.vis.global_.fovy = 45
    model.vis.quality.offsamples = 4
    fonts = {s: ImageFont.load_default(size=s) for s in range(12, 37)}
    encoders = subprocess.check_output([ff.get_ffmpeg_exe(), '-hide_banner', '-encoders'])
    require(b'libx264 ' in encoders, 'missing libx264')
    clips = [prepare(folder, r, model, args.fps) for r in rows]
    counts = {c.row['id']: dict(source=len(c.pose), expected=len(c.samples)) for c in clips}
    if args.check_only:
        print(json.dumps(counts, indent=2))
        return
    out = BASE/'videos'/args.id/f'{args.fps}fps'
    out.mkdir(parents=True, exist_ok=True)
    report = out/'frames.json'
    report.unlink(missing_ok=True)
    with mj.Renderer(model, height=H, width=VIEW) as renderer:
        for clip in clips:
            name = clip.row['id']
            path = out/(name+'.mp4')
            buffers = frames(renderer, model, args.id, clip, fonts)
            counts[name]['decoded'] = encode(path, args.fps, buffers, len(clip.samples))
            print(path, counts[name], flush=True)
    report.write_text(json.dumps(dict(fps=args.fps, clips=counts), indent=2)+'\n')


if __name__ == '__main__':
    main()
