#!/usr/bin/env python3
"""Split the stance-foot slip of a replay (tools/f1_sim2real_metrics.py --out_npz) by what the reference is doing at
that moment and by the age of the robot's stance (sim2real fix #2, audit round 2).

For every substep sample and foot the loaded substeps (normal force > 5 N) are put in one of four classes:
  stance_touchdown  reference foot down, first 2 loaded substeps of a robot stance (the landing surge)
  stance_rest       reference foot down, later loaded substeps (creep in the middle of a stance)
  ref_swing_late    reference foot in swing now and down in the next frame (late landing)
  ref_swing_mid     reference foot in swing now and in the next frame (the robot stays loaded while the reference
                    foot should be off the ground: a merged / missed step)
and the share of the force-weighted slip (sum fn * |v| * dt) and of the loaded substeps is reported per class,
next to the foot speed and the speed of the reference foot in the same substeps.

usage: python tools/f1_slip_decomp.py <replay.npz> [...] [--json out.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SUB_DT = 0.005
LOAD_MIN_N = 5.0
SIDES = ("left", "right")
CLASSES = ("stance_touchdown", "stance_rest", "ref_swing_late", "ref_swing_mid")


def decomp(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    f = z["sub_f"].astype(int)
    n = int(len(z["ref_foot"]))
    rf = z["ref_foot"][:, :, :2]
    rc = z["ref_contact"].astype(bool)
    fps = 50.0
    rv = np.zeros_like(rf)
    rv[1:-1] = (rf[2:] - rf[:-2]) * 0.5 * fps
    rv[0] = (rf[1] - rf[0]) * fps
    rv[-1] = (rf[-1] - rf[-2]) * fps
    rspd = np.linalg.norm(rv, axis=-1)
    res = dict()
    for si, s in enumerate(SIDES):
        fn = z[f"sub_fn_{s}"].astype(float)
        v = np.linalg.norm(z[f"sub_v_{s}"].astype(float), axis=-1)
        loaded = fn > LOAD_MIN_N
        age = np.zeros(len(f), dtype=int)
        for i in range(len(f)):
            age[i] = (age[i - 1] + 1) if (loaded[i] and i > 0 and loaded[i - 1]) else (1 if loaded[i] else 0)
        fnext = np.minimum(f + 1, n - 1)
        c_now = rc[f, si]
        c_next = rc[fnext, si]
        cls = np.full(len(f), -1, dtype=int)
        cls[loaded & c_now & (age <= 2)] = 0
        cls[loaded & c_now & (age > 2)] = 1
        cls[loaded & ~c_now & c_next] = 2
        cls[loaded & ~c_now & ~c_next] = 3
        w = fn * v * SUB_DT
        runs = 0
        for i in np.where(loaded)[0]:
            if i == 0 or not loaded[i - 1]:
                runs += 1
        # reference stance / swing segments and the robot's loaded share inside them
        seg = []
        i = 0
        while i < n:
            j = i
            while j + 1 < n and rc[j + 1, si] == rc[i, si]:
                j += 1
            m = (f >= i) & (f <= j)
            seg.append(dict(contact=bool(rc[i, si]), start=int(i), end=int(j), frames=int(j - i + 1),
                            robot_loaded_share=float(loaded[m].mean()) if m.any() else float("nan"),
                            ref_speed_mean_cms=float(rspd[i:j + 1, si].mean() * 100),
                            robot_speed_mean_cms=float(v[m & loaded].mean() * 100) if (m & loaded).any() else float("nan")))
            i = j + 1
        r = dict()
        for k, name in enumerate(CLASSES):
            m = cls == k
            r[name] = dict(
                slip_share_pct=float(100 * w[m].sum() / w.sum()) if w.sum() > 0 else 0.0,
                loaded_substep_share_pct=float(100 * m.sum() / max(loaded.sum(), 1)),
                speed_mean_cms=float(v[m].mean() * 100) if m.any() else 0.0,
                speed_p90_cms=float(np.percentile(v[m], 90) * 100) if m.any() else 0.0,
                ref_speed_mean_cms=float(rspd[f[m], si].mean() * 100) if m.any() else 0.0,
                force_share_pct=float(100 * fn[m].sum() / max(fn[loaded].sum(), 1e-9)),
            )
        foot_h = z["foot"][:, si, 2]
        rfoot_h = z["ref_foot"][:, si, 2]
        r["summary"] = dict(
            robot_stance_runs=int(runs),
            ref_stance_runs=int(sum(1 for x in seg if x["contact"])),
            ref_swing_runs=int(sum(1 for x in seg if not x["contact"])),
            loaded_substeps=int(loaded.sum()),
            loaded_speed_median_cms=float(np.median(v[loaded]) * 100) if loaded.any() else 0.0,
            loaded_ref_speed_median_cms=float(np.median(rspd[f[loaded], si]) * 100) if loaded.any() else 0.0,
            loaded_ref_speed_mean_cms=float(rspd[f[loaded], si].mean() * 100) if loaded.any() else 0.0,
            force_weighted_speed_cms=float(w.sum() / max(fn[loaded].sum() * SUB_DT, 1e-9) * 100),
            swing_apex_robot_median_m=float(np.median([foot_h[x["start"]:x["end"] + 1].max() for x in seg if not x["contact"]]))
            if any(not x["contact"] for x in seg) else float("nan"),
            swing_apex_ref_median_m=float(np.median([rfoot_h[x["start"]:x["end"] + 1].max() for x in seg if not x["contact"]]))
            if any(not x["contact"] for x in seg) else float("nan"),
        )
        r["ref_segments"] = seg
        res[s] = r
    return res


def print_report(path: Path, res: dict) -> None:
    print(f"== {path.name}")
    for s in SIDES:
        r = res[s]
        sm = r["summary"]
        print(f" [{s}] robot stance runs {sm['robot_stance_runs']} (reference stance runs {sm['ref_stance_runs']}, swing runs "
              f"{sm['ref_swing_runs']}); loaded substeps {sm['loaded_substeps']}, foot speed median "
              f"{sm['loaded_speed_median_cms']:.1f} cm/s, reference-foot speed while the robot is loaded: median "
              f"{sm['loaded_ref_speed_median_cms']:.1f}, mean {sm['loaded_ref_speed_mean_cms']:.1f} cm/s; swing apex robot "
              f"{sm['swing_apex_robot_median_m'] * 100:.1f} cm / reference {sm['swing_apex_ref_median_m'] * 100:.1f} cm")
        print("   %-17s %8s %8s %9s %9s %9s %8s" % ("class", "slip %", "steps %", "v mean", "v p90", "ref v", "load %"))
        for name in CLASSES:
            c = r[name]
            print("   %-17s %8.1f %8.1f %9.1f %9.1f %9.1f %8.1f" % (
                name, c["slip_share_pct"], c["loaded_substep_share_pct"], c["speed_mean_cms"], c["speed_p90_cms"],
                c["ref_speed_mean_cms"], c["force_share_pct"]))
        merged = [x for x in r["ref_segments"] if not x["contact"] and x["robot_loaded_share"] > 0.5 and x["frames"] >= 5]
        missed = [x for x in r["ref_segments"] if x["contact"] and x["robot_loaded_share"] < 0.5]
        print(f"   reference swing segments with the robot loaded > 50 % (>= 5 frames): {len(merged)} of "
              f"{sum(1 for x in r['ref_segments'] if not x['contact'] and x['frames'] >= 5)}; reference stance segments with "
              f"the robot loaded < 50 %: {len(missed)} of {sum(1 for x in r['ref_segments'] if x['contact'])}")


def main(argv: list[str]) -> int:
    args = [a for a in argv[1:] if a != "--json"]
    out = None
    if "--json" in argv:
        out = args[-1]
        args = args[:-1]
    files = [Path(a) for a in args]
    allres = dict()
    for p in files:
        res = decomp(p)
        print_report(p, res)
        allres[p.name] = res
    if out:
        Path(out).write_text(json.dumps(allres, indent=1))
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
