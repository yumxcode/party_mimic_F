"""Frozen simulation recipe for docs/f1_unified_acceptance.md (50 Hz)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FPS = 50
DT = 1 / FPS
BLEND_S = 0.6
DANCE_FRAMES = 1016
ASSETS = {
    "run": ("data/testsets/f1_run_accept_e1b/LAFAN_run_moderate_s2_weichai_f1_29.npz",
            "ac41c90f8f681da23b8b4b192a9fe9386525f60b351292d877e61dfb95940d69"),
    "ref6": ("work/d2/ref6/charleston.npz", "55e01e0b133c2931d2bd55b211b80d85145d826b6dda83ea6ec64d7868b94ca7"),
    "m16": ("work/d2/final/charleston.npz", "91cd352ca8ff65d327e5e0bcad53ab54ffc3f835e26ba18f390adb53c879d7fa"),
}
WALK_SPEEDS = (
    ("vx_0.3", [0.3, 0, 0], 0, 0.20), ("vx_0.6", [0.6, 0, 0], 0, 0.20),
    ("vx_1.0", [1.0, 0, 0], 0, 0.20), ("vx_1.4", [1.4, 0, 0], 0, 0.30),
    ("vy_0.3", [0, 0.3, 0], 1, 0.15), ("vx_minus_0.4", [-0.4, 0, 0], 0, 0.20),
    ("wz_0.5", [0, 0, 0.5], 2, 0.15), ("wz_minus_0.5", [0, 0, -0.5], 2, 0.15),
)
LIMITS = dict(ref_speed=0.10, ref_skate=0.30, forward_mean=0.15, stop=0.10,
              tilt=0.50, walk_enter_s=2.0, settle_rad=0.15, settle_fast_s=0.50,
              settle_max_s=1.0, settle_fraction=0.80, switch_peak_rad=0.50,
              generator_ms=1.0, tracker_ms=3.0, loop_ms=5.0)
DANCE_DELTAS = dict(joint_err_rad=0.05, body_err_local_m=0.03, max_tilt_rad=0.10)
SWITCH_PATHS = (("walk", "run"), ("run", "walk"), ("walk", "charleston"),
                ("charleston", "run"), ("run", "charleston"), ("charleston", "walk"))


def speed_plan():
    spans, events = [], []
    for label, cmd, axis, limit in WALK_SPEEDS:
        f = 250 * len(spans)
        spans.append(dict(label=label, lo=f, hi=f+250, cmd=cmd, axis=axis, limit=limit))
        events.append(dict(f=f, label=label, cmd=cmd))
    # A piecewise-linear 0.3 -> 1.4 -> 0.3 ramp sampled at 50 Hz, within slew.
    f = 250 * len(spans)
    for i in range(301):
        events.append(dict(f=f+i, cmd=[(450 + 11 * min(i, 300-i)) / 1500, 0, 0],
                           **({"label": "ramp"} if i == 0 else {})))
    spans.append(dict(label="ramp", lo=f, hi=f+301))
    f += 301
    events.append(dict(f=f, label="stop", cmd=[0, 0, 0]))
    spans.append(dict(label="stop", lo=f, hi=f+250))
    return dict(frames=f+250, events=events), spans


def switch_plan(run_path, dance_path, run_frames):
    if run_frames < FPS:
        raise ValueError("run reference must provide a full one-second switch window")
    events, spans, f = [], [], 0
    route = ["walk", *(b for _, b in SWITCH_PATHS)]
    for i, mode in enumerate(route):
        label = f"{i}_{mode}"
        if mode == "walk":
            vx, tol = ((1.0, .20), (1.3, .30), (.5, .20))[[0, 2, 6].index(i)]
            args = dict(cmd=[vx, 0, 0], **({"release": True} if i else {}))
            duration = 250
            detail = dict(vx=vx, tol=tol)
        else:
            path, duration = (run_path, run_frames) if mode == "run" else (dance_path, DANCE_FRAMES)
            args = dict(mode=mode, play=str(path), exit="hold")
            detail = dict(clip=str(path))
        events.append(dict(f=f, label=label, **args))
        spans.append(dict(label=label, lo=f, hi=f+duration, mode=mode, **detail))
        f += duration
    return dict(frames=f, events=events), spans
