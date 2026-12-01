#!/usr/bin/env python3
"""Flight-rich window census on roll10 recipe outputs (data side of the R9 follow-up).

For each npz: per-frame metrics (same tools as the library builder), flight mask (both soles > 3 cm), windows of
--win frames at --stride with flight fraction >= --min_flight, evaluated with the loaded gate 7 (15/10), the run
口径 (no double support -> adduction only), the source-pinned-wrist waiver when the raw source is found, and the
F1 speed envelope (v_mean <= 2.4, v_p95 <= 2.7 m/s). Prints per-clip flight %, windows passing, seconds.

Usage: python work/flight_census.py <recipe_dir> [<recipe_dir> ...] --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import f1_build_walk_run_library as B  # noqa: E402
import f1_gate_windows as W  # noqa: E402

B.CLI_ARGS = {"gate7_mode": "loaded", "pitch_lim": 15.0, "roll_lim": 10.0}
RAW = [REPO / "data/umr_f1", REPO / "work/UMR/umr_out/f1_selfretarget"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--win", type=int, default=200)
    ap.add_argument("--min_win", type=int, default=125)
    ap.add_argument("--stride", type=int, default=50)
    ap.add_argument("--min_flight", type=float, default=0.10)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    gargs = B.gate_args()
    model = W.build_model()
    data = mujoco.MjData(model)
    res = []
    for d in a.dirs:
        for p in sorted(d.rglob("*.npz")):
            if "_gates" in p.stem or "summary" in p.stem:
                continue
            m = B.per_frame_metrics_npz(p, model, data)
            T = len(m["joints"])
            fps = m["fps"]
            if T < a.min_win:
                res.append({"clip": str(p.resolve().relative_to(REPO.resolve())), "frames": T, "note": "short"})
                continue
            sm = {s: np.nanmin(m["sole_z"][s], axis=1) for s in ("left", "right")}
            flight = (sm["left"] > 0.03) & (sm["right"] > 0.03)
            v = np.linalg.norm(np.diff(m["root_pos"][:, :2], axis=0), axis=1) * fps
            stem = p.stem.replace("_f1", "")
            cands = [q for root in RAW if root.exists() for q in root.rglob(stem + ".npz")]
            try:
                pinned = B.source_wrist_pin(cands[0]) if cands else set()
            except Exception:  # noqa: BLE001
                pinned = set()
            wins = []
            for i in range(0, T - a.min_win + 1, a.stride):
                b = min(i + a.win, T)
                if b - i < a.min_win:
                    continue
                ff = float(flight[i:b].mean())
                if ff < a.min_flight:
                    continue
                rep = W.gate_window(m, i, b, gargs)
                rep["_joints"] = m["joints"][i:b]
                ok, failed, wav = B.evaluate(rep, "run", pinned)
                vv = v[i:max(b - 1, i + 1)]
                vm, vp = float(vv.mean()), float(np.percentile(vv, 95))
                if vm > 2.4 or vp > 2.7:
                    ok = False
                    failed = list(failed) + [f"speed {vm:.2f}/{vp:.2f}"]
                wins.append({"a": i, "b": b, "flight": ff, "v": vm, "ok": bool(ok), "failed": [str(x)[:40] for x in failed][:3]})
            r = {"clip": str(p.resolve().relative_to(REPO.resolve())), "frames": T, "dur_s": T / fps, "flight_pct": float(flight.mean() * 100),
                 "v_mean": float(v.mean()), "n_windows": len(wins), "pass": sum(1 for w in wins if w["ok"]),
                 "pass_s": sum((w["b"] - w["a"]) for w in wins if w["ok"]) / fps, "windows": wins}
            res.append(r)
            print(f"{p.stem[:40]:40s} {T / fps:6.1f}s flight {r['flight_pct']:5.1f}% v {r['v_mean']:.2f} | windows>=10%: {r['n_windows']:3d} pass {r['pass']:3d} ({r['pass_s']:.0f} s)"
                  + (f"  fails: {sorted(set(f for w in wins if not w['ok'] for f in w['failed']))[:4]}" if wins else ""))
    tot = sum(r.get("pass_s", 0) for r in res)
    print(f"TOTAL passing flight-rich seconds (overlapping windows): {tot:.0f} s from {sum(1 for r in res if r.get('pass'))} clips")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
